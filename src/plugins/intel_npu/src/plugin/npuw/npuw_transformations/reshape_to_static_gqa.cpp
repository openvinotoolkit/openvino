// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "reshape_to_static_gqa.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <unordered_set>
#include <vector>

#include "../logging.hpp"
#include "../util.hpp"
#include "decompose_mla.hpp"
#include "intel_npu/config/npuw.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/multi_head_latent_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/transpose.hpp"

namespace {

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
                    const auto axes = perm->cast_vector<int64_t>();
                    if (axes == std::vector<int64_t>{0, 1, 3, 2}) {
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

// Collects friendly names of every Parameter reachable upstream of `root` (including `root`).
void collect_ancestor_parameters(const std::shared_ptr<ov::Node>& root, std::unordered_set<std::string>& out) {
    if (!root) {
        return;
    }
    std::vector<std::shared_ptr<ov::Node>> stack{root};
    std::unordered_set<const ov::Node*> visited;
    while (!stack.empty()) {
        auto node = std::move(stack.back());
        stack.pop_back();
        if (!node || !visited.insert(node.get()).second) {
            continue;
        }
        if (auto param = ov::as_type_ptr<ov::op::v0::Parameter>(node)) {
            out.insert(param->get_friendly_name());
            continue;
        }
        for (size_t i = 0; i < node->get_input_size(); ++i) {
            stack.push_back(node->input_value(i).get_node_shared_ptr());
        }
    }
}

// Discovers KV-cache/bias Parameters that need reshaping, keyed by Parameter friendly name.
// Also fills `mla_target_capacities` for eligible MLA Parameters (including static-L caches
// needing growth headroom L -> target_capacity).
std::unordered_map<std::string, size_t> find_dynamic_kv_cache_axes(
    const std::shared_ptr<ov::Model>& model,
    size_t max_seq_len,
    std::optional<size_t> explicit_max_context_len,
    std::unordered_map<std::string, size_t>& mla_target_capacities) {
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

    // Discover KV-cache / attention-bias parameters directly from GQA and MLA op ports
    // (no parameter-name assumptions when op ports are available).
    using ov::op::internal::GroupQueryAttention;
    using ov::op::internal::GroupQueryAttentionInputs;
    using ov::op::internal::MultiHeadLatentAttention;
    using ov::op::internal::MultiHeadLatentAttentionInputs;

    // Scan MLA ops first so any rejected MLA's past_kv Parameter (and its upstream
    // ancestor Parameters) are excluded from both GQA port scanning and name fallbacks.
    std::unordered_set<std::string> excluded_mla_past_params;
    for (const auto& node : model->get_ordered_ops()) {
        auto mla = ov::as_type_ptr<MultiHeadLatentAttention>(node);
        if (!mla || !mla->has_past()) {
            continue;
        }
        const auto past_idx = static_cast<size_t>(MultiHeadLatentAttentionInputs::PAST_KV);
        auto past_node = mla->input_value(past_idx).get_node_shared_ptr();
        if (auto direct_past = ov::as_type_ptr<ov::op::v0::Parameter>(past_node)) {
            if (auto axis = resolve_dynamic_axis(direct_past)) {
                const auto rank = direct_past->get_partial_shape().size();
                OPENVINO_ASSERT(rank == 4 && *axis == 2,
                                "MLA KV-cache parameter '",
                                direct_past->get_friendly_name(),
                                "' has its dynamic dimension at axis ",
                                *axis,
                                " of a rank-",
                                rank,
                                " shape, but MultiHeadLatentAttention only stores latent cache capacity at axis 2");
            }
        }
        // Only reshape MLA past_kv when the full specialization invariants hold (exclusive direct
        // past, safe length views, result-only/unused present). Unsafe nodes stay unreshaped.
        if (auto plan = ov::npuw::analyze_mla_node(mla, explicit_max_context_len, max_seq_len)) {
            if (plan->needs_past_reshape && plan->past_kv_param_name.has_value()) {
                result.emplace(*plan->past_kv_param_name, 2u);
                mla_target_capacities[*plan->past_kv_param_name] = plan->target_capacity;
            }
        } else {
            collect_ancestor_parameters(past_node, excluded_mla_past_params);
        }
    }

    for (const auto& node : model->get_ordered_ops()) {
        auto gqa = ov::as_type_ptr<GroupQueryAttention>(node);
        if (!gqa) {
            continue;
        }
        for (auto kv_input : {GroupQueryAttentionInputs::PAST_KEY, GroupQueryAttentionInputs::PAST_VALUE}) {
            const auto idx = static_cast<size_t>(kv_input);
            if (gqa->get_input_size() <= idx) {
                continue;
            }
            const bool allow_transpose_v = (kv_input == GroupQueryAttentionInputs::PAST_VALUE);
            auto kv_param = direct_gqa_kv_parameter(gqa->input_value(idx).get_node_shared_ptr(), allow_transpose_v);
            if (!kv_param || excluded_mla_past_params.count(kv_param->get_friendly_name()) != 0) {
                continue;
            }
            if (auto axis = resolve_dynamic_axis(kv_param)) {
                const auto rank = kv_param->get_partial_shape().size();
                OPENVINO_ASSERT(ov::npuw::util::is_supported_kv_cache_capacity_axis(*axis, rank),
                                "GQA KV-cache parameter '",
                                kv_param->get_friendly_name(),
                                "' has its dynamic dimension at axis ",
                                *axis,
                                " of a rank-",
                                rank,
                                " shape, but GroupQueryAttentionDecomposition only ever reads/writes the "
                                "KV-cache capacity at axis 2 ([batch, kv_heads, capacity, head_size]) or axis 3 "
                                "(--transpose_v layout). Refusing to pin a non-capacity axis to the static "
                                "context length.");
                result.emplace(kv_param->get_friendly_name(), *axis);
            }
        }
        if (gqa->get_input_size() <= static_cast<size_t>(GroupQueryAttentionInputs::ATTENTION_BIAS)) {
            continue;
        }
        auto bias_parameter = ov::as_type_ptr<ov::op::v0::Parameter>(
            gqa->input_value(static_cast<size_t>(GroupQueryAttentionInputs::ATTENTION_BIAS)).get_node_shared_ptr());
        if (!bias_parameter || excluded_mla_past_params.count(bias_parameter->get_friendly_name()) != 0) {
            continue;  // not fed directly by a Parameter or owned by a rejected MLA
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

    // Fallback scan for GQA past_key/past_value Parameters not directly reachable from an op port.
    // The capacity dim is axis 2 of [batch, kv_heads, capacity, head_size], or axis 3
    // under --transpose_v. Axis 0/1 are never the capacity dimension.
    for (const auto& parameter : model->get_parameters()) {
        const auto& name = parameter->get_friendly_name();
        if (result.count(name) != 0 || excluded_mla_past_params.count(name) != 0) {
            continue;
        }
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

// Finds the GQA op that directly reads `parameter` as PAST_KEY/PAST_VALUE/ATTENTION_BIAS,
// used to resolve a Parameter's own target capacity rather than the model-wide max_seq_len.
std::shared_ptr<ov::op::internal::GroupQueryAttention> find_gqa_consuming_parameter(
    const std::shared_ptr<ov::Model>& model,
    const std::shared_ptr<ov::op::v0::Parameter>& parameter) {
    using ov::op::internal::GroupQueryAttention;
    using ov::op::internal::GroupQueryAttentionInputs;
    for (const auto& node : model->get_ordered_ops()) {
        auto gqa = ov::as_type_ptr<GroupQueryAttention>(node);
        if (!gqa) {
            continue;
        }
        for (auto input_idx : {GroupQueryAttentionInputs::PAST_KEY,
                               GroupQueryAttentionInputs::PAST_VALUE,
                               GroupQueryAttentionInputs::ATTENTION_BIAS}) {
            if (gqa->get_input_size() <= static_cast<size_t>(input_idx)) {
                continue;
            }
            auto source = gqa->input_value(static_cast<size_t>(input_idx)).get_node_shared_ptr();
            // Some models may have transposed V
            if (ov::is_type<ov::op::v1::Transpose>(source)) {
                source = source->input_value(0).get_node_shared_ptr();
            }
            if (source == parameter) {
                return gqa;
            }
        }
    }
    return nullptr;
}

// Maps each attention op (both GQA and MLA) to a 0-based sequential decoder layer index
// in op-encounter order, matching rt_info's "sliding_window_layers" numbering in hybrid models.
std::unordered_map<const ov::Node*, int64_t> index_attention_layers(const std::shared_ptr<ov::Model>& model) {
    std::unordered_map<const ov::Node*, int64_t> result;
    int64_t index = 0;
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type_any_of<ov::op::internal::GroupQueryAttention, ov::op::internal::MultiHeadLatentAttention>(
                node)) {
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
                                                 std::optional<size_t> sliding_window_headroom,
                                                 std::optional<size_t> explicit_max_context_len)
    : m_max_seq_len(max_seq_len),
      m_sliding_window_size(sliding_window_size),
      m_sliding_window_headroom(sliding_window_headroom),
      m_explicit_max_context_len(explicit_max_context_len) {}

bool ov::npuw::ReshapeToStaticGQA::run_on_model(const std::shared_ptr<ov::Model>& model) {
    OPENVINO_ASSERT(m_max_seq_len > 0, "ReshapeToStaticGQA requires a positive max_seq_len capacity");
    std::unordered_map<std::string, size_t> mla_target_capacities;
    m_dynamic_kv_cache_axes =
        find_dynamic_kv_cache_axes(model, m_max_seq_len, m_explicit_max_context_len, mla_target_capacities);
    OPENVINO_ASSERT(!m_dynamic_kv_cache_axes.empty(),
                    "GQA model has a dynamic max_seq_len but no resolvable KV-cache Parameter was found");

    // Per-Parameter target capacity: model-wide max_seq_len normally; a sliding-window
    // layer gets its own smaller capacity, in priority order: (1) rt_info metadata, (2)
    // sliding_window_cache=true + local_window_size op attributes, (3) best-effort
    // seqlens-name fallback using the caller-configured default, (4) for an
    // application-managed sliding layer (sliding_window_cache off, local_window_size set,
    // "sliding" sequence-length inputs), the same window + headroom rule as (2).
    auto rt_info_metadata = find_rt_info_sliding_window_metadata(model);
    auto gqa_layer_index =
        rt_info_metadata ? index_attention_layers(model) : std::unordered_map<const ov::Node*, int64_t>{};
    LOG_INFO("ReshapeToStaticGQA: resolving per-layer KV-cache capacity (model-wide max_seq_len="
             << m_max_seq_len << "); rt_info sliding-window metadata " << (rt_info_metadata ? "FOUND" : "NOT found")
             << (rt_info_metadata ? (", " + std::to_string(rt_info_metadata->sliding_layers.size()) +
                                     " layer(s) declared sliding_window_size=" +
                                     std::to_string(rt_info_metadata->sliding_window_size))
                                  : std::string())
             << "; seqlens-name fallback default "
             << (m_sliding_window_size ? ("configured=" + std::to_string(*m_sliding_window_size))
                                       : std::string("not configured")));

    // End-of-pass summary counters -- which mechanism(s) fired for this model.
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

        size_t target_capacity = m_max_seq_len;
        bool resolved = false;
        if (auto mla_cap_it = mla_target_capacities.find(name); mla_cap_it != mla_target_capacities.end()) {
            target_capacity = mla_cap_it->second;
            resolved = true;
            resolved_via_default++;
        }
        auto gqa = resolved ? nullptr : find_gqa_consuming_parameter(model, *it);
        if (gqa && rt_info_metadata) {
            auto layer_it = gqa_layer_index.find(gqa.get());
            if (layer_it != gqa_layer_index.end() && rt_info_metadata->sliding_layers.count(layer_it->second)) {
                target_capacity = std::min(rt_info_metadata->sliding_window_size, m_max_seq_len);
                resolved = true;
                resolved_via_rt_info++;
                LOG_INFO("GQA op '" << gqa->get_friendly_name() << "' (layer " << layer_it->second
                                    << ") is listed in rt_info sliding_window_layers: pinning '" << name
                                    << "' to the declared sliding_window_size of " << target_capacity
                                    << " tokens instead of the model-wide " << m_max_seq_len);
            }
        }
        if (!resolved && gqa && gqa->get_sliding_window_cache()) {
            if (auto window_capacity =
                    sliding_window_target_capacity(*gqa, m_sliding_window_size, m_sliding_window_headroom)) {
                target_capacity = std::min(*window_capacity, m_max_seq_len);
                resolved = true;  // also skip the seqlens-name fallback below
                resolved_via_op_attribute++;
                LOG_INFO("GQA op '" << gqa->get_friendly_name() << "' has sliding_window_cache=true: pinning '" << name
                                    << "' to its own local capacity of " << target_capacity
                                    << " tokens instead of the model-wide " << m_max_seq_len);
            }
        }
        if (!resolved && gqa && m_sliding_window_size && has_sliding_window_seqlens_name(*gqa)) {
            target_capacity = std::min(*m_sliding_window_size, m_max_seq_len);
            resolved = true;
            resolved_via_seqlens_name_fallback++;
            LOG_INFO("GQA op '" << gqa->get_friendly_name()
                                << "' has no rt_info/op-attribute sliding-window signal, but its SEQLENS_K/"
                                   "TOTAL_SEQUENCE_LENGTH input name hints a sliding-window group: pinning '"
                                << name << "' to the configured default capacity of " << target_capacity
                                << " tokens instead of the model-wide " << m_max_seq_len
                                << " (best-effort fallback -- no authoritative source for this model)");
        }
        if (!resolved && gqa && is_app_managed_sliding_window_layer(*gqa)) {
            // No configured capacity (that case was taken just above): size the cache the
            // way the application does, from the op's own window plus the headroom.
            if (auto window_capacity = sliding_window_target_capacity(*gqa, std::nullopt, m_sliding_window_headroom)) {
                target_capacity = std::min(*window_capacity, m_max_seq_len);
                resolved = true;
                resolved_via_app_managed_window++;
                LOG_INFO("GQA op '" << gqa->get_friendly_name()
                                    << "' is an application-managed sliding-window layer (local_window_size="
                                    << gqa->get_local_window_size() << ", sliding_window_cache off): pinning '" << name
                                    << "' to window + headroom = " << target_capacity
                                    << " tokens instead of the model-wide " << m_max_seq_len);
            }
        }
        if (!resolved) {
            resolved_via_default++;
            LOG_INFO("'" << name << "' has no rt_info/op-attribute/seqlens-name sliding-window signal"
                         << (gqa ? "" : " (no owning GQA op found)") << ": pinning it to the model-wide max_seq_len of "
                         << target_capacity << " tokens");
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

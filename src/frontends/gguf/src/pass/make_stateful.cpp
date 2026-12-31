// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/gguf/make_stateful.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/frontend/gguf/set_rows_op.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "pass/lower_set_rows_stateless.hpp"
#include "transformations/utils/utils.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::pass {

namespace {

// The cache is no longer part of the model's IO once rewritten: its Parameter is now a ReadValue
// and its Result an Assign sink. Results must go first so the Parameters have no consumers left.
void finalize_stateful_rewrite(const std::shared_ptr<ov::Model>& model,
                               const ov::ResultVector& results_to_remove,
                               const ov::SinkVector& new_sinks,
                               const ov::ParameterVector& params_to_remove) {
    for (const auto& r : results_to_remove) {
        model->remove_result(r);
    }
    model->add_sinks(new_sinks);
    for (const auto& p : params_to_remove) {
        model->remove_parameter(p);
    }
}

void copy_cache_write_runtime_info(const std::shared_ptr<ov::Node>& write,
                                   const std::shared_ptr<ov::Node>& cache,
                                   const ov::NodeVector& replacements) {
    ov::copy_runtime_info({write, cache}, replacements);
    for (const auto& replacement : replacements)
        replacement->get_rt_info().erase(kv_cache_write_key());
}

// The axis the cache grows along. An un-preallocated cache Parameter states it by construction: it
// is the one dynamic axis (the token count), every other being a static batch / head / head-size.
// A caller that preallocates the cache must say which axis it is, since none is dynamic then.
int64_t resolve_append_axis(const ov::PartialShape& ps, const std::string& cache_name, int64_t requested) {
    const int64_t rank = ps.rank().get_length();
    if (requested >= 0) {
        OPENVINO_ASSERT(requested < rank,
                        "[GGUF] GGUFMakeStateful: append axis ",
                        requested,
                        " is out of range for cache '",
                        cache_name,
                        "' of shape ",
                        ps);
        return requested;
    }
    int64_t axis = -1;
    for (int64_t i = 0; i < rank; ++i) {
        if (ps[i].is_dynamic()) {
            OPENVINO_ASSERT(axis < 0,
                            "[GGUF] GGUFMakeStateful: cache '",
                            cache_name,
                            "' has shape ",
                            ps,
                            " with more than one dynamic axis, so its token axis cannot be inferred; "
                            "construct the pass with an explicit append_axis");
            axis = i;
        }
    }
    OPENVINO_ASSERT(axis >= 0,
                    "[GGUF] GGUFMakeStateful: cache '",
                    cache_name,
                    "' has the fully static shape ",
                    ps,
                    ", so its token axis cannot be inferred; construct the pass with an explicit append_axis");
    return axis;
}

// ggml keeps K-1 convolution samples in [1, B, C, K-1]. Normalize the private state
// to Optimum's [B, C, K] convention before creating its Variable, so the existing
// PagedCausalConv1DFusion can consume it. Keeping one extra sample produces one extra
// convolution output, which is discarded; the remaining outputs are unchanged.
void normalize_causal_conv_state(const std::shared_ptr<ov::op::v0::Parameter>& state,
                                 const std::shared_ptr<ov::op::v0::Result>& state_result) {
    using namespace ov::op;
    const auto shape = state->get_partial_shape();
    if (shape.size() != 4 || shape[0] != 1 || shape[3] == 0 || state->output(0).get_target_inputs().size() != 1)
        return;
    const auto update = ov::as_type_ptr<v8::Slice>(state_result->get_input_node_shared_ptr(0));
    if (!update || update->get_input_size() != 5 || update->output(0).get_target_inputs().size() != 1)
        return;
    const auto constant_is = [](const ov::Output<ov::Node>& value, int64_t expected) {
        const auto constant = ov::as_type_ptr<v0::Constant>(value.get_node_shared_ptr());
        return constant && constant->cast_vector<int64_t>() == std::vector<int64_t>{expected};
    };
    if (!constant_is(update->input_value(1), -shape[3].get_length()) ||
        !constant_is(update->input_value(2), std::numeric_limits<int64_t>::max()) ||
        !constant_is(update->input_value(3), 1) || !constant_is(update->input_value(4), 3))
        return;
    const auto window = ov::as_type_ptr<v0::Concat>(update->get_input_node_shared_ptr(0));
    if (!window || window->get_axis() != 3 || window->get_input_size() != 2 ||
        window->input_value(0) != state->output(0) || window->output(0).get_target_inputs().size() != 2)
        return;
    std::shared_ptr<v1::GroupConvolution> conv;
    for (const auto& input : window->output(0).get_target_inputs()) {
        const auto reshape = ov::as_type_ptr<v1::Reshape>(input.get_node()->shared_from_this());
        if (!reshape || reshape->output(0).get_target_inputs().size() != 1)
            continue;
        const auto consumer = *reshape->output(0).get_target_inputs().begin();
        conv = ov::as_type_ptr<v1::GroupConvolution>(consumer.get_node()->shared_from_this());
    }
    const auto kernel = shape[3].get_length() + 1;
    if (!conv || !conv->get_input_partial_shape(0).compatible(ov::PartialShape({shape[1], shape[2], -1})) ||
        conv->get_input_partial_shape(1) != ov::PartialShape({shape[2], 1, 1, kernel}) ||
        conv->get_strides() != ov::Strides{1} || conv->get_dilations() != ov::Strides{1} ||
        conv->get_pads_begin() != ov::CoordinateDiff{0} || conv->get_pads_end() != ov::CoordinateDiff{0} ||
        conv->get_auto_pad() != ov::op::PadType::EXPLICIT)
        return;

    // Paged conversion moves tokens from axis 3 to axis 0 of the ggml window.
    // Restore token-major order before collapsing axes, then expose [B, C, T].
    const auto token_major = std::make_shared<v1::Transpose>(window->input_value(1),
                                                             v0::Constant::create(ov::element::i64, {4}, {0, 1, 3, 2}));
    const auto pattern =
        v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{0, -1, shape[2].get_length()});
    const auto token_rows = std::make_shared<v1::Reshape>(token_major, pattern, true);
    const auto tokens =
        std::make_shared<v1::Transpose>(token_rows, v0::Constant::create(ov::element::i64, {3}, {0, 2, 1}));
    state->set_partial_shape(ov::PartialShape{shape[1], shape[2], kernel});
    state->validate_and_infer_types();
    const auto concat = std::make_shared<v0::Concat>(ov::OutputVector{state, tokens}, -1);
    const auto convolution = conv->clone_with_new_inputs({concat, conv->input_value(1)});
    const auto end = v0::Constant::create(ov::element::i64, {1}, {std::numeric_limits<int64_t>::max()});
    const auto step = v0::Constant::create(ov::element::i64, {1}, {1});
    const auto axis = v0::Constant::create(ov::element::i64, {1}, {2});
    const auto output = std::make_shared<v8::Slice>(convolution, step, end, step, axis);
    const auto tail = v0::Constant::create(ov::element::i64, {1}, {-kernel});
    const auto new_state = std::make_shared<v8::Slice>(concat, tail, end, step, axis);
    output->set_friendly_name(conv->get_friendly_name());
    new_state->set_friendly_name(update->get_friendly_name());
    ov::copy_runtime_info({state, window, conv, update},
                          {token_major, token_rows, tokens, concat, convolution, output, new_state});
    ov::replace_node(conv, output);
    state_result->input(0).replace_source_output(new_state);
}

// A KV read feeding SDPA: Concat -> [grouped-query broadcast] -> [type alignment] -> [Transpose].
struct KvRead {
    const ov::Node* concat = nullptr;
    std::vector<int64_t> order;  // empty without a Transpose
};

std::optional<KvRead> match_kv_read(const ov::Output<ov::Node>& value, const ov::ResultVector& results) {
    using namespace ov::pass::pattern;
    using ov::pass::operator|;
    auto kv = wrap_type<ov::op::v0::Concat>();
    auto present = kv | std::get<0>(ov::op::util::match_multi_query_bcst(kv));
    // The CPU drops this type alignment before fusing.
    auto like = any_input();
    auto aligned = optional<ov::op::v1::ConvertLike, ov::op::v0::Convert>({present, like}) |
                   optional<ov::op::v0::Convert>({present});
    auto order = wrap_type<ov::op::v0::Constant>();
    Matcher matcher(aligned | wrap_type<ov::op::v1::Transpose>({aligned, order}));
    if (!matcher.match(value))
        return std::nullopt;
    const auto& map = matcher.get_pattern_value_map();
    KvRead read{map.at(kv).get_node(), {}};
    if (map.count(order))
        read.order = ov::as_type_ptr<ov::op::v0::Constant>(map.at(order).get_node_shared_ptr())->cast_vector<int64_t>();
    // Nodes between the cache and SDPA must have no other readers. Walk the matched branch: the
    // grouped-query Multiply accepts either operand order.
    std::unordered_set<const ov::Node*> branch;
    for (const auto& [pattern, bound] : map) {
        if (pattern != like && !ov::is_type<ov::op::v0::Constant>(bound.get_node()))
            branch.insert(bound.get_node());
    }
    for (auto node = value.get_node(); node != read.concat;) {
        if (node->get_output_target_inputs(0).size() != 1)
            return std::nullopt;
        const auto inputs = node->input_values();
        const auto next = std::find_if(inputs.begin(), inputs.end(), [&](const ov::Output<ov::Node>& input) {
            return branch.count(input.get_node());
        });
        if (next == inputs.end())
            return std::nullopt;
        node = next->get_node();
    }
    // The cache feeds SDPA and Assign, plus at most a ShapeOf. Removed Results still hold inputs.
    auto readers = read.concat->get_output_target_inputs(0);
    for (auto it = readers.begin(); it != readers.end();) {
        const auto* result = ov::as_type<ov::op::v0::Result>(it->get_node());
        const bool detached = result && std::none_of(results.begin(), results.end(), [&](const auto& live) {
                                  return live.get() == result;
                              });
        it = detached ? readers.erase(it) : std::next(it);
    }
    const bool shape_of = std::any_of(readers.begin(), readers.end(), [](const ov::Input<ov::Node>& reader) {
        return ov::is_type_any_of<ov::op::v0::ShapeOf, ov::op::v3::ShapeOf>(reader.get_node());
    });
    if (readers.size() != 2 && !(readers.size() == 3 && shape_of))
        return std::nullopt;
    return read;
}

// KV-cache Concats that the CPU StatefulSDPAFusion folds into a stateful SDPA.
std::unordered_set<const ov::Node*> kv_concats_read_by_sdpa(const std::shared_ptr<ov::Model>& model) {
    std::unordered_set<const ov::Node*> concats;
    for (const auto& node : model->get_ops()) {
        if (!ov::is_type<ov::op::v13::ScaledDotProductAttention>(node))
            continue;
        const auto key = match_kv_read(node->input_value(1), model->get_results());
        const auto value = match_kv_read(node->input_value(2), model->get_results());
        if (!key || !value || key->order != value->order)
            continue;
        if (!key->order.empty()) {
            const auto query = ov::as_type_ptr<ov::op::v1::Transpose>(node->get_input_node_shared_ptr(0));
            if (!query || !ov::op::util::has_constant_value(query->get_input_node_shared_ptr(1), key->order))
                continue;
        }
        concats.insert(key->concat);
        concats.insert(value->concat);
    }
    return concats;
}

// The attention translator repeats the K/V heads after the Transpose to [B, H, L, S]:
// cache -> [type alignment] -> Transpose -> Unsqueeze -> Broadcast or Multiply -> Reshape -> SDPA.
// The CPU plugin's StatefulSDPAFusion matches Concat -> head repeat -> [type alignment] -> Transpose -> SDPA,
// so for a state the repeat is moved back before the Transpose.
void repeat_heads_before_transpose(const std::shared_ptr<ov::Node>& cache) {
    using namespace ov::op;
    const auto single_consumer = [](const std::shared_ptr<ov::Node>& node) -> std::shared_ptr<ov::Node> {
        const auto consumers = node->output(0).get_target_inputs();
        return consumers.size() == 1 ? consumers.begin()->get_node()->shared_from_this() : nullptr;
    };
    std::vector<std::shared_ptr<ov::Node>> readers;
    for (const auto& input : cache->output(0).get_target_inputs()) {
        if (input.get_index() == 0)
            readers.push_back(input.get_node()->shared_from_this());
    }
    for (auto reader : readers) {
        std::shared_ptr<ov::Node> align;
        if (ov::is_type_any_of<v1::ConvertLike, v0::Convert>(reader)) {
            align = reader;
            reader = single_consumer(align);
        }
        const auto transpose = ov::as_type_ptr<v1::Transpose>(reader);
        if (!transpose || !ov::op::util::has_constant_value(transpose->get_input_node_shared_ptr(1),
                                                            std::vector<int64_t>{0, 2, 1, 3}))
            continue;
        const auto unsqueeze = ov::as_type_ptr<v0::Unsqueeze>(single_consumer(transpose));
        if (!unsqueeze ||
            !ov::op::util::has_constant_value(unsqueeze->get_input_node_shared_ptr(1), std::vector<int64_t>{2}))
            continue;
        const auto repeat = single_consumer(unsqueeze);
        if (!repeat)
            continue;
        const auto broadcast = ov::as_type_ptr<v3::Broadcast>(repeat);
        if (broadcast ? broadcast->get_broadcast_spec().m_type != ov::op::BroadcastType::BIDIRECTIONAL
                      : !ov::is_type<v1::Multiply>(repeat))
            continue;
        const size_t data_port = repeat->get_input_node_shared_ptr(0) == unsqueeze ? 0 : 1;
        const auto factor = ov::as_type_ptr<v0::Constant>(repeat->get_input_node_shared_ptr(1 - data_port));
        const auto reshape = ov::as_type_ptr<v1::Reshape>(single_consumer(repeat));
        if (!factor || !reshape)
            continue;
        const auto& merged = reshape->get_output_partial_shape(0);
        if (merged.rank().is_dynamic() || merged.size() != 4 || merged[1].is_dynamic() || merged[3].is_dynamic())
            continue;

        // Only the repeat axis may differ from 1: [1, 1, factor, 1, 1]. It moves from 2 to 3 together with
        // the head axis.
        std::shared_ptr<v0::Constant> new_factor;
        if (broadcast) {
            auto target = factor->cast_vector<int64_t>();
            if (target.size() != 5 || target[0] != 1 || target[1] != 1 || target[3] != 1 || target[4] != 1)
                continue;
            std::swap(target[2], target[3]);
            new_factor = v0::Constant::create(factor->get_element_type(), factor->get_shape(), target);
        } else {
            auto shape = factor->get_shape();
            if (shape.size() != 5 || shape[0] != 1 || shape[1] != 1 || shape[3] != 1 || shape[4] != 1)
                continue;
            std::swap(shape[2], shape[3]);
            new_factor = std::make_shared<v0::Constant>(factor->get_element_type(), shape, factor->get_data_ptr());
        }

        // The same nodes are rewired, so that none of them stays a reader of the cache.
        const auto consumers = reshape->output(0).get_target_inputs();
        unsqueeze->input(0).replace_source_output(cache);
        unsqueeze->input(1).replace_source_output(v0::Constant::create(ov::element::i64, ov::Shape{}, {3}));
        repeat->input(1 - data_port).replace_source_output(new_factor);
        reshape->input(1).replace_source_output(
            v0::Constant::create(ov::element::i64,
                                 {4},
                                 std::vector<int64_t>{0, 0, merged[1].get_length(), merged[3].get_length()}));
        for (auto consumer : consumers)
            consumer.replace_source_output(transpose);
        if (align) {
            align->input(0).replace_source_output(reshape);
        } else {
            transpose->input(0).replace_source_output(reshape);
        }
    }
}
}  // namespace

const std::string& gguf_recurrent_states_key() {
    static const std::string key = "gguf_recurrent_states";
    return key;
}

const std::string& gguf_imrope_key() {
    static const std::string key = "gguf_is_imrope";
    return key;
}

const std::string& gguf_swa_window_key() {
    static const std::string key = "gguf_swa_window_size";
    return key;
}

// Rewrite the recurrent (overwritten, non-appending) states into OpenVINO Variables.
//
// A KV cache is found by walking the SetRows writes and is grown with a Concat along its token
// axis. A recurrent state has neither: it is read whole at the start of a step and replaced whole
// at the end, so the graph carries nothing that marks it and the pairing arrives via rt_info (see
// gguf_recurrent_states_key). The rewrite is correspondingly simpler -- ReadValue -> ... -> Assign
// with no Concat, and no beam Gather, since there is no past to reorder.
//
// The init is a zeros Constant, empty along a dynamic axis. Zero is also the correct initial
// value: ggml starts a sequence with a zeroed conv window and delta matrix.
static bool make_recurrent_states_stateful(const std::shared_ptr<ov::Model>& model) {
    using namespace ov::op;
    auto it = model->get_rt_info().find(gguf_recurrent_states_key());
    if (it == model->get_rt_info().end()) {
        return false;
    }
    const auto& flat = it->second.as<std::vector<std::string>>();
    if (flat.empty() || flat.size() % 2 != 0) {
        return false;
    }

    ov::ParameterVector params_to_remove;
    ov::ResultVector results_to_remove;
    ov::SinkVector new_sinks;

    for (size_t i = 0; i + 1 < flat.size(); i += 2) {
        const std::string& in_name = flat[i];
        const std::string& out_name = flat[i + 1];

        auto param = find_parameter(model, in_name);
        if (!param) {
            continue;  // already rewritten (a second run of this pass)
        }
        OPENVINO_ASSERT(param->get_partial_shape().rank().is_static(),
                        "[GGUF] GGUFMakeStateful: recurrent state '",
                        in_name,
                        "' must have a static rank, got ",
                        param->get_partial_shape());

        // Translation names each Result after the output it holds.
        std::shared_ptr<v0::Result> state_result;
        for (const auto& r : model->get_results()) {
            if (r->get_friendly_name() == out_name) {
                state_result = r;
                break;
            }
        }
        OPENVINO_ASSERT(state_result, "[GGUF] GGUFMakeStateful: no Result produces recurrent state '", out_name, "'");

        normalize_causal_conv_state(param, state_result);
        const auto& ps = param->get_partial_shape();
        const auto et = param->get_element_type();
        auto var = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{ps, et, in_name});
        // A dynamic axis (a state that grows, such as an append-only cache) starts empty.
        ov::Shape init_shape;
        for (const auto& dim : ps)
            init_shape.push_back(dim.is_static() ? static_cast<size_t>(dim.get_length()) : 0);
        auto init = v0::Constant::create(et, init_shape, std::vector<float>(ov::shape_size(init_shape) ? 1 : 0, 0.0f));
        auto read_value = std::make_shared<v6::ReadValue>(init, var);
        read_value->set_friendly_name(in_name);
        ov::replace_node(param, read_value);

        new_sinks.push_back(std::make_shared<v6::Assign>(state_result->input_value(0), var));
        model->add_variables({var});
        results_to_remove.push_back(state_result);
        params_to_remove.push_back(param);
    }

    if (params_to_remove.empty()) {
        return false;
    }
    finalize_stateful_rewrite(model, results_to_remove, new_sinks, params_to_remove);
    return true;
}

bool GGUFMakeStateful::run_on_model(const std::shared_ptr<ov::Model>& model) {
    using namespace ov::op;
    // beam_idx reorders the past cache along the batch axis for beam search (identity at batch 1 /
    // beam_idx [0], but emitting it is what lets CPU's stateful_sdpa_fusion match). It belongs to
    // the STATE, so this pass owns it: it indexes an OpenVINO cache that ggml has no equivalent
    // of, so no decoder should declare it. Created here, next to its only consumer (the Gather
    // below); a model that already has one (a caller that declared it, or a second run of this
    // pass) keeps it.
    auto beam_idx = find_parameter(model, m_beam_idx_name);
    const bool created_beam_idx = beam_idx == nullptr;
    if (created_beam_idx) {
        beam_idx = std::make_shared<v0::Parameter>(ov::element::i32, ov::PartialShape{ov::Dimension()});
        beam_idx->set_friendly_name(m_beam_idx_name);
        beam_idx->output(0).set_names({m_beam_idx_name});
    }

    // Only a write into a model Parameter is a cache write; the rest (e.g. MoE routing writes) are
    // left to the default stateless lowering. A converted stateless model carries the same writes
    // already lowered to ScatterUpdate and marked by LowerSetRowsStateless. Collect first, then
    // rewrite, so the graph is not mutated while being walked.
    struct CacheWrite {
        std::shared_ptr<ov::Node> write;
        ov::Output<ov::Node> new_rows;
        std::shared_ptr<v0::Parameter> cache;
    };
    std::vector<CacheWrite> cache_writes;
    for (const auto& node : model->get_ops()) {
        CacheWrite write{node, {}, nullptr};
        if (ov::as_type_ptr<SetRows>(node)) {
            write.new_rows = node->input_value(0);
            write.cache = ov::as_type_ptr<v0::Parameter>(node->input_value(2).get_node_shared_ptr());
        } else if (node->get_rt_info().count(kv_cache_write_key())) {
            const auto scatter = ov::as_type_ptr<v3::ScatterUpdate>(node->get_input_node_shared_ptr(0));
            const auto flat = scatter ? ov::as_type_ptr<v1::Reshape>(scatter->get_input_node_shared_ptr(0)) : nullptr;
            write.cache = flat ? ov::as_type_ptr<v0::Parameter>(flat->get_input_node_shared_ptr(0)) : nullptr;
            OPENVINO_ASSERT(ov::is_type<v1::Reshape>(node) && write.cache,
                            "[GGUF] GGUFMakeStateful: malformed lowered KV cache write '",
                            node->get_friendly_name(),
                            "'");
            write.new_rows = scatter->input_value(2);
        }
        if (write.cache && !m_skip_caches.count(write.cache->get_friendly_name())) {
            cache_writes.push_back(std::move(write));
        }
    }
    // A model can have recurrent states and no KV cache at all (an all-linear-attention stack),
    // so the recurrent rewrite must not sit behind this early return.
    if (cache_writes.empty()) {
        return make_recurrent_states_stateful(model);
    }

    ov::ParameterVector params_to_remove;
    ov::ResultVector results_to_remove;
    ov::SinkVector new_sinks;
    struct Cache {
        std::shared_ptr<v6::ReadValue> read_value;
        const ov::Node* concat;
        ov::Shape empty_shape;
    };
    std::vector<Cache> caches;
    // Same beam_idx Gather axis for every cache; hoisted out of the loop below.
    auto axis0 = v0::Constant::create(ov::element::i64, ov::Shape{}, {0});

    for (const auto& [write, rows, cache_param] : cache_writes) {
        auto new_rows = rows;
        const auto& cache_name = cache_param->get_friendly_name();
        const auto& ps = cache_param->get_partial_shape();
        const auto et = cache_param->get_element_type();
        OPENVINO_ASSERT(ps.rank().is_static(),
                        "[GGUF] GGUFMakeStateful requires a static cache rank, got ",
                        ps,
                        " for '",
                        cache_name,
                        "'");
        const int64_t axis = resolve_append_axis(ps, cache_name, m_append_axis);

        // The state holds however many tokens have accumulated, so the append axis is dynamic on the
        // Variable and its initial extent is 0 (no past on the first inference). Every other axis
        // keeps the Parameter's declared dimension and so must be static to build the init constant.
        ov::PartialShape var_shape = ps;
        var_shape[0] = ov::Dimension::dynamic();
        var_shape[axis] = ov::Dimension::dynamic();
        auto var = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{var_shape, et, cache_name});

        ov::Shape init_shape;
        for (int64_t i = 0; i < ps.rank().get_length(); ++i) {
            if (i == axis) {
                init_shape.push_back(0);
                continue;
            }
            OPENVINO_ASSERT(ps[i].is_static(),
                            "[GGUF] GGUFMakeStateful requires static non-token cache dims, got ",
                            ps,
                            " for '",
                            cache_name,
                            "'");
            init_shape.push_back(static_cast<size_t>(ps[i].get_length()));
        }
        // Empty init: required, not cosmetic -- CPU's MemoryInputSDPA aborts on a MemoryInput with
        // zero parent edges (see the header note).
        auto init = v0::Constant::create(et, init_shape, std::vector<float>{});
        auto read_value = std::make_shared<v6::ReadValue>(init, var);

        // The SetRows placeholder presents the new rows flattened to [.., 1, tokens, row_size] (see
        // translate_set_rows), which need not be the cache's own split of those same elements -- e.g.
        // a [1, tokens, n_head_kv, head_size] cache receives [1, 1, tokens, n_head_kv*head_size]. So
        // re-split them against the cache layout before the Concat: the token axis is -1, the axes
        // after it take the cache's static dims, and the axes before it are copied from the incoming
        // data (special_zero's 0) to stay valid under either token-axis layout.
        std::vector<int64_t> split_pattern;
        for (int64_t i = 0; i < ps.rank().get_length(); ++i) {
            split_pattern.push_back(i < axis ? 0 : (i == axis ? -1 : ps[i].get_length()));
        }
        auto split_shape = v0::Constant::create(ov::element::i64, {split_pattern.size()}, split_pattern);
        new_rows = std::make_shared<v1::Reshape>(new_rows, split_shape, true);

        // Reorder the past by beam_idx before appending, so each beam continues its own history.
        auto past = std::make_shared<v8::Gather>(read_value, beam_idx, axis0);
        auto concat = std::make_shared<v0::Concat>(ov::OutputVector{past, new_rows}, axis);
        caches.push_back({read_value, concat.get(), init_shape});
        concat->set_friendly_name(write->get_friendly_name());
        ov::Output<ov::Node> committed = concat;
        ov::NodeVector replacements =
            {beam_idx, init, read_value, split_shape, new_rows.get_node_shared_ptr(), axis0, past, concat};
        const auto& info = write->get_rt_info();
        if (const auto it = info.find("gguf.draft_context"); it != info.end()) {
            ov::Output<ov::Node> context;
            for (const auto& node : model->get_ordered_ops())
                if (node->get_friendly_name() == it->second.as<std::string>())
                    context = node;
            OPENVINO_ASSERT(context.get_node(), "[GGUF] missing draft context boundary");
            auto shape = std::make_shared<v3::ShapeOf>(context, ov::element::i64);
            auto count = std::make_shared<v8::Gather>(shape, v0::Constant::create(ov::element::i64, {1}, {2}), axis0);
            auto context_rows = std::make_shared<v8::Slice>(new_rows,
                                                            v0::Constant::create(ov::element::i64, {1}, {0}),
                                                            count,
                                                            v0::Constant::create(ov::element::i64, {1}, {1}),
                                                            v0::Constant::create(ov::element::i64, {1}, {axis}));
            committed = std::make_shared<v0::Concat>(ov::OutputVector{past, context_rows}, axis);
            replacements.insert(replacements.end(), {shape, count, context_rows, committed.get_node_shared_ptr()});
        }
        auto assign = std::make_shared<v6::Assign>(committed, var);
        replacements.push_back(assign);
        copy_cache_write_runtime_info(write, cache_param, replacements);
        new_sinks.push_back(assign);

        // The stateless graph returns each updated cache as a Result; in the stateful form the Assign
        // sink above takes that role, so those Results go. Identify them as the Results reading THIS
        // write -- not by matching the cache's name, which only happens to work while the builder
        // names a cache's write after the cache itself. Collect them before replace_node, while the
        // write is still the node they read.
        for (const auto& consumer : write->output(0).get_target_inputs()) {
            if (auto r = ov::as_type_ptr<v0::Result>(consumer.get_node()->shared_from_this())) {
                results_to_remove.push_back(r);
            }
        }

        // Every remaining consumer of the write (attention's read of the cache) now reads the grown
        // Concat instead.
        ov::replace_node(write, concat);
        repeat_heads_before_transpose(concat);
        model->add_variables({var});

        params_to_remove.push_back(cache_param);
    }

    // Only now, having actually built the Gathers that read it -- so a pass that converted nothing
    // adds no input.
    if (created_beam_idx) {
        model->add_parameters({beam_idx});
    }
    finalize_stateful_rewrite(model, results_to_remove, new_sinks, params_to_remove);

    // Fused caches must start with the beam_idx batch. Plain CPU states need a constant init:
    // a computed one pins the empty token axis and ignores resets.
    const auto sdpa_caches = kv_concats_read_by_sdpa(model);
    auto batch = std::make_shared<v3::ShapeOf>(beam_idx, ov::element::i64);
    for (const auto& cache : caches) {
        if (!sdpa_caches.count(cache.concat))
            continue;
        const auto& shape = cache.empty_shape;
        auto target = std::make_shared<v0::Concat>(
            ov::OutputVector{batch,
                             v0::Constant::create(ov::element::i64,
                                                  {shape.size() - 1},
                                                  std::vector<int64_t>(shape.begin() + 1, shape.end()))},
            0);
        cache.read_value->input(0).replace_source_output(
            std::make_shared<v3::Broadcast>(v0::Constant::create(cache.read_value->get_output_element_type(0), {}, {0}),
                                            target));
    }

    // Recurrent states are independent of the KV caches; a hybrid stack (qwen35) has both.
    make_recurrent_states_stateful(model);

    model->validate_nodes_and_infer_types();
    return true;
}

}  // namespace ov::frontend::gguf::pass

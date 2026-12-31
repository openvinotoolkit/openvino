// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mask_linear_attention_padding.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../logging.hpp"
#include "../util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "right_align_mask_slice_for_conv.hpp"

namespace {

namespace opv0 = ov::op::v0;
namespace opv1 = ov::op::v1;
namespace opv8 = ov::op::v8;

constexpr size_t kSeqAxis = 2;
constexpr auto kPaddingApplied = "npuw_linear_attention_padding_applied";

struct ConvSite {
    std::shared_ptr<opv0::Concat> concat;    // Concat(past [B,C,K], x [B,C,L]) along the sequence axis
    size_t kernel;                           // K, the width of the carried history
    size_t seq_len;                          // L, the number of tokens of the chunk
    std::shared_ptr<opv0::Parameter> state;  // the past conv state parameter the history comes from
};

struct SsmSite {
    std::shared_ptr<ov::op::v5::Loop> loop;
    size_t gate_input;                       // Loop input index of the per-token decay g
    size_t beta_input;                       // Loop input index of the per-token update gate beta
    size_t seq_len;                          // L, the number of tokens of the chunk
    std::shared_ptr<opv0::Parameter> state;  // the past ssm state parameter the recurrence starts from
};

// The selective-scan Loop of Mamba2: the decay dA = exp(dt * A) and the update dB * x are computed outside
// of the Loop and sliced per token, the body only computes state * dA + dBx.
using InputPath = std::vector<ov::Input<ov::Node>>;  // ordered from the Loop input back to the time step

struct Mamba2Site {
    size_t seq_len;                          // L, the number of tokens of the chunk
    std::shared_ptr<opv0::Parameter> state;  // the past ssm state parameter the recurrence starts from
    InputPath decay_path;
    InputPath update_path;
};

bool has_name(const ov::descriptor::Tensor& tensor, const char* kind, const std::string& past_or_present) {
    const std::string needle = std::string(".") + kind + ".";
    return std::any_of(tensor.get_names().begin(), tensor.get_names().end(), [&](const std::string& name) {
        return name.find(needle) != std::string::npos && ov::npuw::util::matchLinCacheString(name, past_or_present);
    });
}

bool is_past_state(const ov::Output<ov::Node>& output, const char* kind) {
    const auto param = ov::as_type_ptr<opv0::Parameter>(output.get_node_shared_ptr());
    return param && has_name(param->get_output_tensor(0), kind, "past");
}

// Concat(past conv state, x) along the last axis. The state may reach the Concat directly or through a
// Transpose which re-lays it out.
std::optional<ConvSite> match_conv(const std::shared_ptr<ov::Node>& node) {
    const auto concat = ov::as_type_ptr<opv0::Concat>(node);
    if (!concat || concat->get_input_size() != 2) {
        return std::nullopt;
    }
    const auto& out_shape = concat->get_output_partial_shape(0);
    if (out_shape.rank().is_dynamic() || out_shape.size() != 3 ||
        ov::util::normalize_axis(concat->get_axis(), 3) != static_cast<int64_t>(kSeqAxis)) {
        return std::nullopt;
    }

    auto state = concat->input_value(0);
    if (const auto transpose = ov::as_type_ptr<opv1::Transpose>(state.get_node_shared_ptr())) {
        state = transpose->input_value(0);
    }
    if (!is_past_state(state, "conv")) {
        return std::nullopt;
    }
    const auto state_param = ov::as_type_ptr<opv0::Parameter>(state.get_node_shared_ptr());

    // The output rank does not prove the input ranks: one rank-dynamic input is enough to infer it.
    const auto& history = concat->get_input_partial_shape(0);
    const auto& tokens = concat->get_input_partial_shape(1);
    for (const auto& shape : {history, tokens}) {
        if (shape.rank().is_dynamic() || shape.size() != 3 || shape[kSeqAxis].is_dynamic()) {
            return std::nullopt;
        }
    }
    return ConvSite{concat,
                    static_cast<size_t>(history[kSeqAxis].get_length()),
                    static_cast<size_t>(tokens[kSeqAxis].get_length()),
                    state_param};
}

// The only consumer of `output`, when it is of type T.
template <class T>
std::shared_ptr<ov::Node> sole_consumer(const ov::Output<ov::Node>& output) {
    const auto targets = output.get_target_inputs();
    if (targets.size() != 1 || !ov::is_type<T>(targets.begin()->get_node())) {
        return nullptr;
    }
    return targets.begin()->get_node()->shared_from_this();
}

// Skips an optional Convert (e.g. f16 -> f32) that is the only consumer of the node.
std::shared_ptr<ov::Node> skip_convert(const std::shared_ptr<ov::Node>& node) {
    if (const auto convert = sole_consumer<opv0::Convert>(node->output(0))) {
        return convert;
    }
    return node;
}

// Skips an optional Convert that produces the value, looking at the node that feeds it.
std::shared_ptr<ov::Node> skip_convert_producer(const std::shared_ptr<ov::Node>& node) {
    return ov::is_type<opv0::Convert>(node) ? node->input_value(0).get_node_shared_ptr() : node;
}

// g: [Convert] -> Exp -> Unsqueeze -> Multiply(state, .). Returns that Multiply, the decayed state.
std::shared_ptr<ov::Node> match_gate(const std::shared_ptr<opv0::Parameter>& gate) {
    auto node = sole_consumer<opv0::Exp>(skip_convert(gate)->output(0));
    node = node ? sole_consumer<opv0::Unsqueeze>(node->output(0)) : nullptr;
    return node ? sole_consumer<opv1::Multiply>(node->output(0)) : nullptr;
}

// beta: [Convert] -> Multiply(delta, .) -> Unsqueeze -> Multiply(key, .) -> Add(decayed_state, .).
// Returns that Add, the updated state.
std::shared_ptr<ov::Node> match_beta(const std::shared_ptr<opv0::Parameter>& beta,
                                     const std::shared_ptr<ov::Node>& decayed_state) {
    auto node = sole_consumer<opv1::Multiply>(skip_convert(beta)->output(0));
    node = node ? sole_consumer<opv0::Unsqueeze>(node->output(0)) : nullptr;
    node = node ? sole_consumer<opv1::Multiply>(node->output(0)) : nullptr;
    node = node ? sole_consumer<opv1::Add>(node->output(0)) : nullptr;
    const bool adds_to_decayed_state = node && (node->input_value(0).get_node() == decayed_state.get() ||
                                                node->input_value(1).get_node() == decayed_state.get());
    return adds_to_decayed_state ? node : nullptr;
}

struct CarriedState {
    std::shared_ptr<opv0::Parameter> state;     // the past ssm state parameter of the model
    std::shared_ptr<opv0::Parameter> state_in;  // the body parameter the state is carried in
    std::shared_ptr<ov::op::util::SubGraphOp::MergedInputDescription> state_merge;
};

// The single past ssm state the Loop carries over its iterations, optionally converted on the way in.
std::optional<CarriedState> find_carried_state(const std::shared_ptr<ov::op::v5::Loop>& loop) {
    const auto body = loop->get_function();
    std::shared_ptr<opv0::Parameter> state;
    std::shared_ptr<opv0::Parameter> state_in;
    std::shared_ptr<ov::op::util::SubGraphOp::MergedInputDescription> state_merge;
    for (const auto& desc : loop->get_input_descriptions()) {
        auto source = loop->input_value(desc->m_input_index);
        if (ov::is_type<opv0::Convert>(source.get_node())) {
            source = source.get_node()->input_value(0);
        }
        if (is_past_state(source, "ssm")) {
            if (state) {
                return std::nullopt;
            }
            state = ov::as_type_ptr<opv0::Parameter>(source.get_node_shared_ptr());
            state_in = body->get_parameters().at(desc->m_body_parameter_index);
            state_merge = ov::as_type_ptr<ov::op::util::SubGraphOp::MergedInputDescription>(desc);
        }
    }
    if (!state || !state_merge) {
        return std::nullopt;
    }
    return CarriedState{state, state_in, state_merge};
}

// The recurrence Loop of GatedDeltaNet: q, k, v are sliced as [B,H,L,D] and the two per-token scalars
// g and beta as [B,H,L]. g and beta are identified by the body, see match_gate and match_beta.
std::optional<SsmSite> match_ssm(const std::shared_ptr<ov::Node>& node) {
    const auto loop = ov::as_type_ptr<ov::op::v5::Loop>(node);
    if (!loop) {
        return std::nullopt;
    }
    const auto body = loop->get_function();
    std::vector<std::pair<size_t, std::shared_ptr<opv0::Parameter>>> per_token_scalars;
    for (const auto& desc : loop->get_input_descriptions()) {
        const auto slice = ov::as_type_ptr<ov::op::util::SubGraphOp::SliceInputDescription>(desc);
        if (!slice || slice->m_axis != static_cast<int64_t>(kSeqAxis)) {
            continue;
        }
        const auto& shape = loop->get_input_partial_shape(slice->m_input_index);
        if (shape.rank().is_dynamic() || shape.size() != 3) {
            continue;
        }
        per_token_scalars.emplace_back(slice->m_input_index, body->get_parameters().at(slice->m_body_parameter_index));
    }
    if (per_token_scalars.size() != 2) {
        return std::nullopt;
    }

    // The scalars are told apart by how the body uses them, not by elimination: g decays the state and beta
    // scales the delta that is added to the decayed state, so a zero g / beta is an identity step.
    size_t gate = 0;
    size_t beta = 0;
    std::shared_ptr<ov::Node> decayed_state;
    std::shared_ptr<ov::Node> updated_state;
    bool found = false;
    for (const auto& [gate_candidate, beta_candidate] : {std::pair{0u, 1u}, std::pair{1u, 0u}}) {
        decayed_state = match_gate(per_token_scalars[gate_candidate].second);
        updated_state = decayed_state ? match_beta(per_token_scalars[beta_candidate].second, decayed_state) : nullptr;
        if (updated_state) {
            gate = per_token_scalars[gate_candidate].first;
            beta = per_token_scalars[beta_candidate].first;
            found = true;
            break;
        }
    }
    if (!found) {
        return std::nullopt;
    }
    const auto& seq_dim = loop->get_input_partial_shape(gate)[kSeqAxis];
    if (seq_dim.is_dynamic()) {
        return std::nullopt;
    }

    const auto carried_state = find_carried_state(loop);
    if (!carried_state) {
        return std::nullopt;
    }
    const auto& state = carried_state->state;
    const auto& state_in = carried_state->state_in;
    const auto& state_merge = carried_state->state_merge;

    // Nothing else updates the state after the delta is added: the Add (optionally converted back) is
    // what the next iteration starts from.
    const auto carried = body->get_results().at(state_merge->m_body_value_index)->input_value(0).get_node_shared_ptr();
    if (skip_convert_producer(carried) != updated_state) {
        return std::nullopt;
    }

    // The decay is applied to the state the recurrence carries, not to some other tensor.
    const auto is_state_in = [&](const ov::Output<ov::Node>& value) {
        const auto node = ov::is_type<opv0::Convert>(value.get_node()) ? value.get_node()->input_value(0).get_node()
                                                                       : value.get_node();
        return node == state_in.get();
    };
    if (!is_state_in(decayed_state->input_value(0)) && !is_state_in(decayed_state->input_value(1))) {
        return std::nullopt;
    }
    return SsmSite{loop, gate, beta, static_cast<size_t>(seq_dim.get_length()), state};
}

// True for the ops which only re-lay out their first input.
bool is_layout_op(const ov::Node* node) {
    return ov::is_type<opv0::Squeeze>(node) || ov::is_type<ov::op::v15::Squeeze>(node) ||
           ov::is_type<opv0::Unsqueeze>(node) || ov::is_type<opv1::Reshape>(node) || ov::is_type<opv0::Convert>(node);
}

// The input reading the value which `input` gets through ops which only re-lay it out.
ov::Input<ov::Node> skip_layout_ops(const ov::Input<ov::Node>& input) {
    const auto node = input.get_source_output().get_node();
    return is_layout_op(node) ? skip_layout_ops(node->input(0)) : input;
}

// True when the batch and token axes of `from` are still the two leading axes of `to`.
bool keeps_token_axes(const ov::Output<ov::Node>& from, const ov::Output<ov::Node>& to) {
    const auto& source = from.get_partial_shape();
    const auto& result = to.get_partial_shape();
    return source.rank().is_static() && result.rank().is_static() && source.size() >= 2 && result.size() >= 2 &&
           source[0] == result[0] && source[1] == result[1];
}

// Record the layout ops that keep every token in its place so that shared ops can be cloned later.
void skip_token_preserving_ops(InputPath& path) {
    auto* node = path.back().get_source_output().get_node();
    while (is_layout_op(node) && keeps_token_axes(node->input_value(0), node->output(0))) {
        path.push_back(node->input(0));
        node = path.back().get_source_output().get_node();
    }
}

// Follow `input` (and any layout ops) to its producer of type T.
template <class T>
std::shared_ptr<T> follow_input(InputPath& path, const ov::Input<ov::Node>& input) {
    path.push_back(input);
    skip_token_preserving_ops(path);
    return ov::as_type_ptr<T>(path.back().get_source_output().get_node_shared_ptr());
}

// The inputs of an elementwise `product` which have its token axes: a lower rank would be aligned with other axes
// by the broadcast, and a different leading dimension would be repeated over the tokens.
std::vector<ov::Input<ov::Node>> token_aligned_factors(const std::shared_ptr<opv1::Multiply>& product) {
    std::vector<ov::Input<ov::Node>> factors;
    for (const auto& factor : product->inputs()) {
        const auto value = factor.get_source_output();
        if (value.get_partial_shape().rank() == product->get_output_partial_shape(0).rank() &&
            keeps_token_axes(value, product->output(0))) {
            factors.push_back(factor);
        }
    }
    return factors;
}

// The paths from dA = Exp(dt * A) and dBx = (dt * B) * x to their common time step dt.
std::optional<std::pair<InputPath, InputPath>> find_time_step(const ov::Input<ov::Node>& decay,
                                                              const ov::Input<ov::Node>& update) {
    InputPath decay_path;
    InputPath update_path;
    const auto exp = follow_input<opv0::Exp>(decay_path, decay);
    const auto decay_product = exp ? follow_input<opv1::Multiply>(decay_path, exp->input(0)) : nullptr;
    const auto update_product = follow_input<opv1::Multiply>(update_path, update);
    if (!decay_product || !update_product) {
        return std::nullopt;
    }
    for (const auto& decay_factor : token_aligned_factors(decay_product)) {
        auto decay_dt_path = decay_path;
        decay_dt_path.push_back(decay_factor);
        skip_token_preserving_ops(decay_dt_path);
        for (const auto& update_factor : token_aligned_factors(update_product)) {
            auto scaled_path = update_path;
            const auto scaled = follow_input<opv1::Multiply>(scaled_path, update_factor);
            if (!scaled) {
                continue;
            }
            for (const auto& factor : token_aligned_factors(scaled)) {
                auto update_dt_path = scaled_path;
                update_dt_path.push_back(factor);
                skip_token_preserving_ops(update_dt_path);
                if (update_dt_path.back().get_source_output() == decay_dt_path.back().get_source_output()) {
                    return std::make_pair(std::move(decay_dt_path), std::move(update_dt_path));
                }
            }
        }
    }
    return std::nullopt;
}

// Mask after any common layout ops when possible, so both paths keep the same dt output for FuseSSMLoop.
void trim_shared_time_step_tail(InputPath& decay, InputPath& update) {
    size_t trim = 0;
    for (size_t offset = 1; offset < std::min(decay.size(), update.size()); ++offset) {
        const auto decay_index = decay.size() - offset;
        const auto update_index = update.size() - offset;
        if (decay[decay_index] != update[update_index] || !is_layout_op(decay[decay_index].get_node())) {
            break;
        }
        const auto source = decay[decay_index - 1].get_source_output();
        if (source != update[update_index - 1].get_source_output()) {
            break;
        }
        if (source.get_partial_shape().rank() == 3) {
            trim = offset;
        }
    }
    for (; trim > 0; --trim) {
        decay.pop_back();
        update.pop_back();
    }
}

// The selective-scan Loop of Mamba2: the state carried to the next iteration is
// Add(Multiply(state, dA), dBx), where dA and dBx are per-token slices of two Loop inputs computed from the same
// time step dt. A token with dt = 0 has dA = 1 and dBx = 0, which is an identity step.
std::optional<Mamba2Site> match_mamba2(const std::shared_ptr<ov::Node>& node) {
    const auto loop = ov::as_type_ptr<ov::op::v5::Loop>(node);
    if (!loop) {
        return std::nullopt;
    }
    const auto carried_state = find_carried_state(loop);
    if (!carried_state) {
        return std::nullopt;
    }
    const auto& state = carried_state->state;
    const auto& state_in = carried_state->state_in;
    const auto& state_merge = carried_state->state_merge;
    const auto body = loop->get_function();

    std::map<const ov::Node*, std::shared_ptr<ov::op::util::SubGraphOp::SliceInputDescription>> sliced;
    for (const auto& desc : loop->get_input_descriptions()) {
        if (const auto slice = ov::as_type_ptr<ov::op::util::SubGraphOp::SliceInputDescription>(desc)) {
            sliced.emplace(body->get_parameters().at(slice->m_body_parameter_index).get(), slice);
        }
    }
    const auto sliced_input = [&](const ov::Input<ov::Node>& value) {
        const auto it = sliced.find(skip_layout_ops(value).get_source_output().get_node());
        return it == sliced.end() ? nullptr : it->second;
    };
    const auto is_state_in = [&](const ov::Output<ov::Node>& value) {
        const auto node = ov::is_type<opv0::Convert>(value.get_node()) ? value.get_node()->input_value(0).get_node()
                                                                       : value.get_node();
        return node == state_in.get();
    };

    const auto carried = body->get_results().at(state_merge->m_body_value_index)->input_value(0).get_node_shared_ptr();
    const auto updated = ov::as_type_ptr<opv1::Add>(skip_convert_producer(carried));
    if (!updated) {
        return std::nullopt;
    }
    std::shared_ptr<ov::op::util::SubGraphOp::SliceInputDescription> decay;
    std::shared_ptr<ov::op::util::SubGraphOp::SliceInputDescription> update;
    for (size_t decayed_port : {0u, 1u}) {
        const auto decayed = ov::as_type_ptr<opv1::Multiply>(updated->get_input_node_shared_ptr(decayed_port));
        const auto update_candidate = sliced_input(updated->input(1 - decayed_port));
        if (!decayed || !update_candidate) {
            continue;
        }
        for (size_t state_port : {0u, 1u}) {
            const auto decay_candidate = sliced_input(decayed->input(1 - state_port));
            if (is_state_in(decayed->input_value(state_port)) && decay_candidate &&
                decay_candidate != update_candidate) {
                decay = decay_candidate;
                update = update_candidate;
            }
        }
    }
    if (!decay || !update) {
        return std::nullopt;
    }

    // Iteration i consumes token i: both are sliced one token at a time from the first one, along the axis 1, and
    // have the same static number of tokens.
    const auto& decay_shape = loop->get_input_partial_shape(decay->m_input_index);
    const auto& update_shape = loop->get_input_partial_shape(update->m_input_index);
    const auto token_by_token = [](const ov::op::util::SubGraphOp::SliceInputDescription& slice) {
        return slice.m_start == 0 && slice.m_stride == 1 && slice.m_part_size == 1 && slice.m_end == -1;
    };
    if (decay_shape.rank().is_dynamic() || update_shape.rank().is_dynamic() || !token_by_token(*decay) ||
        !token_by_token(*update)) {
        return std::nullopt;
    }
    const auto decay_axis = ov::util::normalize_axis(decay->m_axis, decay_shape.rank().get_length());
    const auto update_axis = ov::util::normalize_axis(update->m_axis, update_shape.rank().get_length());
    if (decay_axis != 1 || update_axis != 1 || decay_shape[1].is_dynamic() || decay_shape[1] != update_shape[1]) {
        return std::nullopt;
    }
    auto paths = find_time_step(loop->input(decay->m_input_index), loop->input(update->m_input_index));
    if (!paths) {
        return std::nullopt;
    }
    const auto& time_step_shape = paths->first.back().get_partial_shape();
    if (time_step_shape.rank().is_dynamic() || time_step_shape.size() != 3 || time_step_shape[1] != decay_shape[1]) {
        return std::nullopt;
    }
    trim_shared_time_step_tail(paths->first, paths->second);
    return Mamba2Site{static_cast<size_t>(decay_shape[1].get_length()),
                      state,
                      std::move(paths->first),
                      std::move(paths->second)};
}

void mask_time_step_on_path(InputPath& path, ov::Output<ov::Node> masked) {
    // Keep unmatched consumers on the original graph. Clone from dt up to the shared producer nearest the Loop.
    size_t join = 0;
    while (join + 1 < path.size() && path[join].get_source_output().get_target_inputs().size() == 1) {
        ++join;
    }
    for (size_t i = path.size() - 1; i > join; --i) {
        const auto& input = path[i];
        const auto node = input.get_node()->shared_from_this();
        auto inputs = node->input_values();
        inputs.at(input.get_index()) = masked;
        auto clone = node->clone_with_new_inputs(inputs);
        clone->set_friendly_name(node->get_friendly_name() + "/pad_aware/" + clone->get_name());
        ov::copy_runtime_info(node, clone);
        masked = clone->output(path[i - 1].get_source_output().get_index());
    }
    path[join].replace_source_output(masked);
}

// value * mask, with the mask converted to the type of the value. One converted mask per type is kept.
std::shared_ptr<ov::Node> multiply_by_mask(const ov::Output<ov::Node>& value,
                                           const ov::Output<ov::Node>& mask,
                                           std::map<ov::element::Type_t, ov::Output<ov::Node>>& mask_by_type) {
    const auto type = value.get_element_type();
    auto mask_it = mask_by_type.find(type);
    if (mask_it == mask_by_type.end()) {
        ov::Output<ov::Node> converted = mask;
        if (type != mask.get_element_type()) {
            converted = std::make_shared<opv0::Convert>(mask, type);
            ov::copy_runtime_info(mask.get_node_shared_ptr(), converted.get_node_shared_ptr());
        }
        mask_it = mask_by_type.emplace(type, converted).first;
    }
    return std::make_shared<opv1::Multiply>(value, mask_it->second);
}

// True when the sites together consume every past state parameter of the given kind.
template <class... Sites>
bool covers_all_states(const std::shared_ptr<ov::Model>& model, const char* kind, const Sites&... sites) {
    std::set<const ov::Node*> covered;
    const auto cover = [&](const auto& site_list) {
        for (const auto& site : site_list) {
            covered.insert(site.state.get());
        }
    };
    (cover(sites), ...);
    for (const auto& param : model->get_parameters()) {
        if (has_name(param->get_output_tensor(0), kind, "past") && covered.count(param.get()) == 0) {
            return false;
        }
    }
    return true;
}

std::shared_ptr<opv0::Parameter> find_attention_mask(const std::shared_ptr<ov::Model>& model) {
    for (const auto& param : model->get_parameters()) {
        const auto& names = param->get_output_tensor(0).get_names();
        if (names.count(ov::npuw::attention_mask_name) != 0 ||
            param->get_friendly_name() == ov::npuw::attention_mask_name) {
            return param;
        }
    }
    return nullptr;
}

std::shared_ptr<opv0::Constant> i64_const(const std::vector<int64_t>& values, const ov::Shape& shape) {
    return opv0::Constant::create(ov::element::i64, shape, values);
}

std::shared_ptr<opv0::Constant> i64_scalar(int64_t value) {
    return i64_const({value}, ov::Shape{});
}

std::shared_ptr<opv0::Constant> i64_vector(int64_t value) {
    return i64_const({value}, ov::Shape{1});
}

// Columns of the conv input that receive the history: pad + [0, K). The real tokens of the chunk start at
// column K + pad of the Concat, so writing the history there puts it right in front of them:
//   [h0 h1 h2 h3 | 0 0 x2 x3] -> [h0 h1 h0 h1 h2 h3 x2 x3]  (K = 4, L = 4, pad = 2).
// The leading `pad` columns keep whatever they held: they only reach the convolution outputs of the padded
// positions, which are identity steps for the ssm state and are masked out everywhere else.
ov::Output<ov::Node> make_history_columns(const ov::Output<ov::Node>& pad, size_t kernel) {
    std::vector<int64_t> offsets(kernel);
    for (size_t i = 0; i < kernel; ++i) {
        offsets[i] = static_cast<int64_t>(i);
    }
    return std::make_shared<opv1::Add>(pad, i64_const(offsets, ov::Shape{kernel}))->output(0);
}

}  // namespace

bool ov::npuw::MaskLinearAttentionPadding::run_on_model(const std::shared_ptr<ov::Model>& model) {
    const auto& rt_info = model->get_rt_info();
    if (const auto applied = rt_info.find(kPaddingApplied);
        applied != rt_info.end() && applied->second.is<bool>() && applied->second.as<bool>()) {
        return false;
    }

    size_t past_conv_count = 0;
    size_t past_ssm_count = 0;
    for (const auto& param : model->get_parameters()) {
        past_conv_count += has_name(param->get_output_tensor(0), "conv", "past") ? 1u : 0u;
        past_ssm_count += has_name(param->get_output_tensor(0), "ssm", "past") ? 1u : 0u;
    }
    if (past_conv_count == 0 && past_ssm_count == 0) {
        return false;
    }

    std::vector<ConvSite> conv_sites;
    std::vector<SsmSite> ssm_sites;
    std::vector<Mamba2Site> mamba2_sites;
    for (const auto& node : model->get_ordered_ops()) {
        if (auto conv = match_conv(node)) {
            conv_sites.push_back(*conv);
        } else if (auto ssm = match_ssm(node)) {
            ssm_sites.push_back(*ssm);
        } else if (auto mamba2 = match_mamba2(node)) {
            mamba2_sites.push_back(std::move(*mamba2));
        }
    }
    if (!covers_all_states(model, "conv", conv_sites) || !covers_all_states(model, "ssm", ssm_sites, mamba2_sites)) {
        LOG_WARN("MaskLinearAttentionPadding: "
                 << conv_sites.size() << " conv and " << ssm_sites.size() + mamba2_sites.size()
                 << " ssm sites do not cover all " << past_conv_count << " conv and " << past_ssm_count
                 << " ssm states, model left unchanged: a partial prefill chunk may corrupt them");
        return false;
    }

    // The sequence length of the chunk must be the same for all states.
    std::optional<size_t> seq_len;
    auto accept_seq_len = [&](size_t length) {
        if (seq_len && *seq_len != length) {
            return false;
        }
        seq_len = length;
        return true;
    };
    for (const auto& site : conv_sites) {
        if (!accept_seq_len(site.seq_len)) {
            LOG_WARN("MaskLinearAttentionPadding: conv sequence length differs between layers, model left unchanged: a "
                     "partial prefill chunk may corrupt the states");
            return false;
        }
    }
    for (const auto& site : ssm_sites) {
        if (!accept_seq_len(site.seq_len)) {
            LOG_WARN("MaskLinearAttentionPadding: ssm sequence length differs between layers, model left unchanged: a "
                     "partial prefill chunk may corrupt the states");
            return false;
        }
    }
    for (const auto& site : mamba2_sites) {
        if (!accept_seq_len(site.seq_len)) {
            LOG_WARN("MaskLinearAttentionPadding: ssm sequence length differs between layers, model left unchanged: a "
                     "partial prefill chunk may corrupt the states");
            return false;
        }
    }

    const auto attention_mask = find_attention_mask(model);
    if (!attention_mask || attention_mask->get_partial_shape().is_dynamic() ||
        attention_mask->get_partial_shape().size() != 2 ||
        static_cast<size_t>(attention_mask->get_partial_shape()[1].get_length()) < *seq_len) {
        LOG_WARN(
            "MaskLinearAttentionPadding: static rank-2 attention_mask is not found, model left unchanged: a partial "
            "prefill chunk may corrupt the states");
        return false;
    }

    // Mask of the chunk: the last L columns of the attention mask. The padding is at its beginning.
    const int64_t total = attention_mask->get_partial_shape()[1].get_length();
    const int64_t len = static_cast<int64_t>(*seq_len);
    const auto chunk_mask = std::make_shared<opv8::Slice>(attention_mask,
                                                          i64_vector(total - len),
                                                          i64_vector(total),
                                                          i64_vector(1),
                                                          i64_vector(1));
    chunk_mask->set_friendly_name("lincache_chunk_mask");
    ov::copy_runtime_info(attention_mask, chunk_mask);
    const auto valid_tokens = std::make_shared<opv1::ReduceSum>(chunk_mask, i64_const({0, 1}, ov::Shape{2}), false);
    const auto pad = std::make_shared<opv1::Subtract>(i64_scalar(len), valid_tokens);

    std::map<size_t, ov::Output<ov::Node>> columns_by_kernel;
    const auto seq_axis = i64_scalar(static_cast<int64_t>(kSeqAxis));
    for (const auto& site : conv_sites) {
        auto columns_it = columns_by_kernel.find(site.kernel);
        if (columns_it == columns_by_kernel.end()) {
            columns_it = columns_by_kernel.emplace(site.kernel, make_history_columns(pad, site.kernel)).first;
        }

        // The history [B, C, K] is written over K columns of the Concat, nothing else of it is touched.
        const auto consumers = site.concat->output(0).get_target_inputs();
        const auto reordered = std::make_shared<ov::op::v3::ScatterUpdate>(site.concat,
                                                                           columns_it->second,
                                                                           site.concat->input_value(0),
                                                                           seq_axis);
        reordered->set_friendly_name(site.concat->get_friendly_name() + "/pad_aware");
        for (auto consumer : consumers) {
            consumer.replace_source_output(reordered);
        }
    }

    if (!ssm_sites.empty()) {
        // [B, 1, L], broadcast over the heads of the per-token [B, H, L] scalars.
        const auto mask_per_token = std::make_shared<opv0::Unsqueeze>(chunk_mask, i64_vector(1));
        // One mask per precision, shared by all the gates and betas of that precision.
        std::map<ov::element::Type_t, ov::Output<ov::Node>> mask_by_type;
        for (const auto& site : ssm_sites) {
            for (const auto input_idx : {site.gate_input, site.beta_input}) {
                const auto source = site.loop->input_value(input_idx);
                const auto masked = multiply_by_mask(source, mask_per_token, mask_by_type);
                site.loop->input(input_idx).replace_source_output(masked);
            }
        }
    }

    // Select zero even if a padded dt is infinite or NaN. For finite A, B and x, this gives dA = 1 and dBx = 0.
    if (!mamba2_sites.empty()) {
        // [B, L, 1], broadcast over the heads of the [B, L, H] time step.
        const auto mask_per_token = std::make_shared<opv0::Unsqueeze>(chunk_mask, i64_vector(2));
        const auto is_valid = std::make_shared<opv0::Convert>(mask_per_token, ov::element::boolean);
        ov::copy_runtime_info(chunk_mask, {mask_per_token, is_valid});
        for (auto& site : mamba2_sites) {
            const auto time_step = site.decay_path.back().get_source_output();
            const auto zero = opv0::Constant::create(time_step.get_element_type(), ov::Shape{}, {0});
            const auto masked = std::make_shared<opv1::Select>(is_valid, time_step, zero);
            ov::copy_runtime_info(time_step.get_node_shared_ptr(), {zero, masked});
            mask_time_step_on_path(site.decay_path, masked);
            mask_time_step_on_path(site.update_path, masked);
        }
    }

    model->validate_nodes_and_infer_types();
    model->set_rt_info(true, kPaddingApplied);
    LOG_DEBUG("MaskLinearAttentionPadding: " << conv_sites.size() << " conv and "
                                             << ssm_sites.size() + mamba2_sites.size()
                                             << " ssm states are padding-safe (chunk length " << len << ")");
    return true;
}

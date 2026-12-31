// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "canonicalize_kv_cache_layout.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

#include "../logging.hpp"
#include "../util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/gather_base.hpp"

// The NPU plugin is not linked with openvino::conditional_compilation, so openvino/cc/pass/itt.hpp is not
// available here. Same definition as its default (not selective build) branch; see also insert_vocab_sub128.cpp.
#ifndef RUN_ON_MODEL_SCOPE
#    define RUN_ON_MODEL_SCOPE(region)
#endif

namespace {

// Swaps the sequence and head axes; its own inverse.
constexpr std::array<int64_t, 4> SWAP_SEQ_HEADS{0, 2, 1, 3};

// A state appended to in the graph: Parameter -> (Convert | batch Gather)* -> Concat -> Convert* -> Result.
struct State {
    std::shared_ptr<ov::op::v0::Parameter> past;
    std::shared_ptr<ov::op::v0::Concat> concat;
    std::vector<std::shared_ptr<ov::Node>> past_path;     // from the Parameter up to the Concat
    std::vector<std::shared_ptr<ov::Node>> present_path;  // from the Concat up to the Result
    bool shared = false;                                  // the Concat ends in more than one Result
};

using States = std::map<ov::Node*, State>;  // keyed by the Concat

// One read of a state by attention:
// Concat -> [Unsqueeze -> Broadcast -> Reshape] -> Transpose[0, 2, 1, 3] -> ScaledDotProductAttention,
// with Convert nodes anywhere in between.
struct Read {
    const State* state = nullptr;
    std::shared_ptr<ov::Node> transpose;
    std::vector<ov::element::Type> conversions;  // those before the Transpose, ordered from the Concat
    int64_t heads = 0;
    int64_t repeats = 1;
    int64_t head_size = 0;
    bool repeated = false;    // the head repetition ops are present
    ov::NodeVector replaced;  // the ops from the Transpose up to the Concat, which the rebuilt read stands for
};

std::shared_ptr<ov::Node> source(const std::shared_ptr<ov::Node>& node, size_t port = 0) {
    return node->input_value(port).get_node_shared_ptr();
}

std::optional<std::vector<int64_t>> constant_values(const std::shared_ptr<ov::Node>& node) {
    if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
        return constant->cast_vector<int64_t>();
    }
    return std::nullopt;
}

bool has_static_dim(const ov::PartialShape& shape, size_t axis, int64_t value) {
    return shape[axis].is_static() && shape[axis].get_length() == value;
}

bool is_vector(const ov::Output<ov::Node>& value) {
    const auto rank = value.get_partial_shape().rank();
    return rank.is_static() && rank.get_length() == 1;
}

// A beam reorder: it keeps the rank, so axis 0 stays the batch for the ops after it.
bool is_batch_gather(const std::shared_ptr<ov::Node>& node) {
    const auto gather = ov::as_type_ptr<ov::op::v8::Gather>(node);
    if (!gather || gather->get_batch_dims() != 0 || !is_vector(gather->input_value(1))) {
        return false;
    }
    const auto axis = constant_values(source(gather, 2));
    return axis && axis->size() == 1 && axis->front() == 0;
}

States find_states(const std::shared_ptr<ov::Model>& model) {
    States states;
    for (const auto& result : model->get_results()) {
        std::vector<std::shared_ptr<ov::Node>> present_path{result};
        auto node = source(result);
        while (ov::is_type<ov::op::v0::Convert>(node)) {
            present_path.push_back(node);
            node = source(node);
        }
        const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(node);
        if (!concat || concat->get_input_size() != 2) {
            continue;
        }
        present_path.push_back(concat);

        std::vector<std::shared_ptr<ov::Node>> past_path{concat};
        node = source(concat);
        while (ov::is_type<ov::op::v0::Convert>(node) || is_batch_gather(node)) {
            past_path.push_back(node);
            node = source(node);
        }
        const auto past = ov::as_type_ptr<ov::op::v0::Parameter>(node);
        if (!past) {
            continue;
        }
        past_path.push_back(past);

        std::reverse(past_path.begin(), past_path.end());
        std::reverse(present_path.begin(), present_path.end());
        const auto [state, added] =
            states.emplace(concat.get(), State{past, concat, std::move(past_path), std::move(present_path)});
        if (!added) {
            state->second.shared = true;
        }
    }
    return states;
}

// The first input of these carries the data; the others describe shapes or indices.
bool is_single_data_input(const std::shared_ptr<ov::Node>& node) {
    return ov::is_type<ov::op::v1::Reshape>(node) || ov::is_type<ov::op::v3::Broadcast>(node) ||
           ov::is_type<ov::op::v0::Unsqueeze>(node) || ov::is_type<ov::op::v0::Squeeze>(node) ||
           ov::is_type<ov::op::v1::Transpose>(node) || ov::is_type<ov::op::v0::Tile>(node) ||
           ov::is_type<ov::op::v8::Gather>(node) || ov::is_type<ov::op::v8::Slice>(node) ||
           ov::is_type<ov::op::v0::Convert>(node);
}

// True if the past data also reaches another Concat, so that moving this state would move a part of another.
bool feeds_another_concat(const State& state) {
    std::vector<std::shared_ptr<ov::Node>> pending{state.past};
    std::unordered_set<ov::Node*> visited;
    while (!pending.empty()) {
        const auto node = pending.back();
        pending.pop_back();
        for (const auto& target : node->output(0).get_target_inputs()) {
            const auto consumer = target.get_node()->shared_from_this();
            if (consumer == state.concat) {
                continue;
            }
            if (ov::is_type<ov::op::v0::Concat>(consumer)) {
                return true;
            }
            if (target.get_index() == 0 && is_single_data_input(consumer) && visited.insert(consumer.get()).second) {
                pending.push_back(consumer);
            }
        }
    }
    return false;
}

// True if the past reaches the append as an operand other than the first, which moving the past would change too.
bool appends_past_again(const State& state) {
    for (const auto& node : state.past_path) {
        for (const auto& target : node->output(0).get_target_inputs()) {
            if (target.get_node() == state.concat.get() && target.get_index() != 0) {
                return true;
            }
        }
    }
    return false;
}

bool has_name(const ov::Output<ov::Node>& port, const std::string& name) {
    return port.get_names().count(name) != 0;
}

// The name NPUW classifies the port as a KV cache by, or an empty string.
std::string cache_name(const ov::Output<ov::Node>& port) {
    for (const auto& name : port.get_names()) {
        if (ov::npuw::util::isKVCacheName(name)) {
            return name;
        }
    }
    return {};
}

// The name of the past of a KV cache, as StatefulToStateless restores it and NPUW reads it, or an empty string if
// the port has no such name or several.
std::string past_cache_name(const ov::Output<ov::Node>& port) {
    std::string found;
    for (const auto& name : port.get_names()) {
        if (ov::npuw::util::isPastKeyValuesKey(name) || ov::npuw::util::isPastKeyValuesValue(name)) {
            if (!found.empty()) {
                return {};
            }
            found = name;
        }
    }
    return found;
}

// A state to move must be a KV cache by its past and present names, and own these ports alone: inputs and outputs
// of the model's own can have the same dataflow, but their layout is the caller's. Every KV cache port must be part
// of such a state, as later steps assume one layout for all of the cache.
bool covers_the_cache(const std::shared_ptr<ov::Model>& model,
                      const States& states,
                      const std::set<ov::Node*>& proven) {
    std::map<ov::Node*, size_t> pasts, presents;  // ports owned by the proven states
    for (const auto& concat : proven) {
        const auto& state = states.at(concat);
        if (state.shared || feeds_another_concat(state) || appends_past_again(state)) {
            LOG_DEBUG("KV cache layout: " << state.concat->get_friendly_name() << " shares its past or present");
            return false;
        }
        const auto past_name = past_cache_name(state.past->output(0));
        if (past_name.empty() || !has_name(state.present_path.back()->output(0),
                                           ov::npuw::util::past_key_values_to_present_name(past_name))) {
            LOG_DEBUG("KV cache layout: " << state.concat->get_friendly_name() << " is not a KV cache state");
            return false;
        }
        ++pasts[state.past.get()];
        ++presents[state.present_path.back().get()];
    }
    for (const auto& parameter : model->get_parameters()) {
        const auto name = cache_name(parameter->output(0));
        if (name.empty()) {
            continue;
        }
        if (pasts[parameter.get()] != 1) {
            LOG_DEBUG("KV cache layout: no proven present state for " << name);
            return false;
        }
    }
    for (const auto& result : model->get_results()) {
        const auto name = cache_name(result->output(0));
        if (!name.empty() && presents[result.get()] != 1) {
            LOG_DEBUG("KV cache layout: no proven past state for " << name);
            return false;
        }
    }
    return true;
}

// Collects the states whose data reaches `node` without passing through a matrix multiplication or attention.
void find_states_read(const std::shared_ptr<ov::Node>& node,
                      const States& states,
                      std::unordered_set<ov::Node*>& visited,
                      std::set<ov::Node*>& read) {
    if (!visited.insert(node.get()).second) {
        return;
    }
    if (states.count(node.get())) {
        read.insert(node.get());
        return;
    }
    if (ov::is_type<ov::op::v0::Parameter>(node) || ov::is_type<ov::op::v0::Constant>(node) ||
        ov::is_type<ov::op::v0::MatMul>(node) || ov::is_type<ov::op::v13::ScaledDotProductAttention>(node) ||
        ov::is_type<ov::op::v3::ShapeOf>(node)) {
        return;
    }
    const size_t data_inputs = is_single_data_input(node) ? 1 : node->get_input_size();
    for (size_t i = 0; i < data_inputs; ++i) {
        find_states_read(source(node, i), states, visited, read);
    }
}

// A size in the ops that repeat the cache heads: a known number, or the batch or sequence size of the cache.
struct Dim {
    enum class Kind { SIZE, BATCH, SEQ, INFERRED, OTHER };
    Kind kind = Kind::OTHER;
    int64_t size = 0;

    bool operator==(const Dim& other) const {
        const bool comparable = kind == Kind::SIZE || kind == Kind::BATCH || kind == Kind::SEQ;
        return comparable && kind == other.kind && (kind != Kind::SIZE || size == other.size);
    }
};

using Dims = std::optional<std::vector<Dim>>;

// True if every value of `from` is the same value in `to`.
bool is_lossless(const ov::element::Type& from, const ov::element::Type& to) {
    if (!from.is_integral_number() || !to.is_integral_number()) {
        return false;
    }
    if (from.is_signed() == to.is_signed()) {
        return to.bitwidth() >= from.bitwidth();
    }
    return to.is_signed() && to.bitwidth() > from.bitwidth();
}

Dim known(int64_t size) {
    return {Dim::Kind::SIZE, size};
}

// Shapes of the data and shape values between a cache and attention, written in the cache's own batch and
// sequence sizes. Anything it cannot follow is reported as unknown, never guessed from partial shapes.
class CacheShapes {
public:
    explicit CacheShapes(const State& state) : m_state(state) {}

    // The shape of a tensor.
    Dims of(const ov::Output<ov::Node>& data) const {
        const auto node = data.get_node_shared_ptr();
        if (node == m_state.concat) {
            return appended(node->output(0), Dim::Kind::SEQ);
        }
        // The two operands of the append have the cache's batch, and a sequence size of their own.
        if (data == m_state.concat->input_value(0) || data == m_state.concat->input_value(1)) {
            return appended(data, Dim::Kind::OTHER);
        }
        if (ov::is_type<ov::op::v0::Convert>(node)) {
            return of(node->input_value(0));
        }
        if (ov::is_type<ov::op::v0::Unsqueeze>(node)) {
            return unsqueezed(node);
        }
        if (const auto broadcast = ov::as_type_ptr<ov::op::v3::Broadcast>(node)) {
            return broadcasted(broadcast);
        }
        if (const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(node)) {
            return reshaped(reshape);
        }
        return std::nullopt;
    }

private:
    Dims appended(const ov::Output<ov::Node>& data, Dim::Kind sequence) const {
        const auto& shape = data.get_partial_shape();
        const auto& cache = m_state.concat->get_output_partial_shape(0);
        if (shape.rank().is_dynamic() || shape.size() != 4 || cache.rank().is_dynamic() || cache.size() != 4) {
            return std::nullopt;
        }
        std::vector<Dim> dims(4);
        dims[0] = cache[0].is_static() ? known(cache[0].get_length()) : Dim{Dim::Kind::BATCH, 0};
        dims[1] = {sequence, 0};
        if (sequence == Dim::Kind::SEQ && cache[1].is_static()) {
            dims[1] = known(cache[1].get_length());
        }
        for (const size_t axis : {2, 3}) {
            if (cache[axis].is_static()) {
                dims[axis] = known(cache[axis].get_length());
            }
        }
        return dims;
    }

    // The values of a shape tensor.
    Dims values(const ov::Output<ov::Node>& shape) const {
        const auto node = shape.get_node_shared_ptr();
        if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
            std::vector<Dim> dims;
            for (const auto value : constant->cast_vector<int64_t>()) {
                dims.push_back(known(value));
            }
            return dims;
        }
        if (ov::is_type<ov::op::v3::ShapeOf>(node)) {
            return of(node->input_value(0));
        }
        if (ov::is_type<ov::op::v0::Convert>(node) &&
            !is_lossless(node->get_input_element_type(0), node->get_output_element_type(0))) {
            return std::nullopt;
        }
        if (ov::is_type<ov::op::v0::Convert>(node) || ov::is_type<ov::op::v0::Unsqueeze>(node) ||
            ov::is_type<ov::op::v0::Squeeze>(node)) {
            return values(node->input_value(0));
        }
        // Shapes are followed as flat lists, so only vectors can be indexed or joined.
        if (const auto gather = ov::as_type_ptr<ov::op::util::GatherBase>(node)) {
            if (!is_vector(node->input_value(0)) || gather->get_batch_dims() != 0) {
                return std::nullopt;
            }
            const auto data = values(node->input_value(0));
            const auto indices = constant_values(source(node, 1));
            const auto axis = constant_values(source(node, 2));
            if (!data || !indices || !axis || *axis != std::vector<int64_t>{0}) {
                return std::nullopt;
            }
            std::vector<Dim> dims;
            const auto size = static_cast<int64_t>(data->size());
            for (const auto index : *indices) {
                const auto position = index < 0 ? index + size : index;
                if (position < 0 || position >= size) {
                    return std::nullopt;
                }
                dims.push_back((*data)[position]);
            }
            return dims;
        }
        if (const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(node)) {
            if (concat->get_axis() != 0 && concat->get_axis() != -1) {
                return std::nullopt;
            }
            std::vector<Dim> dims;
            for (const auto& input : concat->input_values()) {
                if (!is_vector(input)) {
                    return std::nullopt;
                }
                const auto part = values(input);
                if (!part) {
                    return std::nullopt;
                }
                dims.insert(dims.end(), part->begin(), part->end());
            }
            return dims;
        }
        return std::nullopt;
    }

    Dims unsqueezed(const std::shared_ptr<ov::Node>& node) const {
        auto dims = of(node->input_value(0));
        const auto axes = constant_values(source(node, 1));
        if (!dims || !axes || axes->size() != 1) {
            return std::nullopt;
        }
        const auto rank = static_cast<int64_t>(dims->size()) + 1;
        const auto axis = axes->front() < 0 ? axes->front() + rank : axes->front();
        if (axis < 0 || axis >= rank) {
            return std::nullopt;
        }
        dims->insert(dims->begin() + axis, known(1));
        return dims;
    }

    Dims broadcasted(const std::shared_ptr<ov::op::v3::Broadcast>& node) const {
        const auto mode = node->get_broadcast_spec().m_type;
        if (mode != ov::op::BroadcastType::NUMPY && mode != ov::op::BroadcastType::BIDIRECTIONAL) {
            return std::nullopt;
        }
        auto dims = of(node->input_value(0));
        const auto target = values(node->input_value(1));
        if (!dims || !target || target->size() > dims->size()) {
            return std::nullopt;
        }
        const size_t offset = dims->size() - target->size();
        for (size_t i = 0; i < target->size(); ++i) {
            const auto& wanted = (*target)[i];
            auto& dim = (*dims)[offset + i];
            if (wanted == known(1) || wanted == dim) {
                continue;
            }
            if (!(dim == known(1))) {
                return std::nullopt;
            }
            dim = wanted;
        }
        return dims;
    }

    Dims reshaped(const std::shared_ptr<ov::op::v1::Reshape>& node) const {
        const auto input = of(node->input_value(0));
        auto target = values(node->input_value(1));
        if (!input || !target) {
            return std::nullopt;
        }
        for (size_t i = 0; i < target->size(); ++i) {
            auto& dim = (*target)[i];
            if (dim == known(-1)) {
                dim = {Dim::Kind::INFERRED, 0};
            } else if (dim == known(0) && node->get_special_zero()) {
                if (i >= input->size()) {
                    return std::nullopt;
                }
                dim = (*input)[i];
            }
        }
        return target;
    }

    const State& m_state;
};

// True if the Broadcast repeats the head axis alone and the Reshape merges the repeats into it, keeping the
// batch and sequence axes as they are. Sets `repeats`.
bool repeats_heads(const State& state,
                   const ov::Output<ov::Node>& expanded,
                   const ov::Output<ov::Node>& merged,
                   int64_t heads,
                   int64_t& repeats) {
    const CacheShapes shapes(state);
    const auto cache = shapes.of(state.concat->output(0));
    const auto wide = shapes.of(expanded);
    const auto flat = shapes.of(merged);
    if (!cache || !wide || !flat || wide->size() != 5 || flat->size() != 4) {
        return false;
    }
    if (!((*wide)[0] == (*cache)[0] && (*wide)[1] == (*cache)[1] && (*wide)[2] == (*cache)[2] &&
          (*wide)[4] == (*cache)[3]) ||
        (*wide)[3].kind != Dim::Kind::SIZE || (*wide)[3].size < 1) {
        return false;
    }
    repeats = (*wide)[3].size;
    // Keeps heads * repeats in range, here and where the repetition is rebuilt.
    if (heads < 1 || repeats > std::numeric_limits<int64_t>::max() / heads) {
        return false;
    }
    const std::vector<Dim> expected{(*cache)[0], (*cache)[1], known(heads * repeats), (*cache)[3]};
    // At most one size is inferred, and then it follows from the other three.
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!((*flat)[i] == expected[i]) && (*flat)[i].kind != Dim::Kind::INFERRED) {
            return false;
        }
    }
    return true;
}

std::optional<Read> match_read(const std::shared_ptr<ov::Node>& attention_input, const States& states) {
    Read read;
    auto node = attention_input;
    const auto skip_conversions = [&]() {
        while (const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(node)) {
            read.conversions.push_back(convert->get_destination_type());
            read.replaced.push_back(node);
            node = source(node);
        }
    };

    // Conversions after the Transpose stay where they are: its other consumers must not see them.
    while (ov::is_type<ov::op::v0::Convert>(node)) {
        node = source(node);
    }
    auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(node);
    if (!transpose) {
        return std::nullopt;
    }
    const auto order = constant_values(source(node, 1));
    if (!order || !std::equal(order->begin(), order->end(), SWAP_SEQ_HEADS.begin(), SWAP_SEQ_HEADS.end())) {
        return std::nullopt;
    }
    read.transpose = std::move(transpose);
    read.replaced.push_back(read.transpose);
    node = source(node);
    skip_conversions();

    std::shared_ptr<ov::Node> reshape, broadcast, unsqueeze;
    if (ov::is_type<ov::op::v1::Reshape>(node)) {
        reshape = node;
        node = source(node);
        if (!ov::is_type<ov::op::v3::Broadcast>(node)) {
            return std::nullopt;
        }
        broadcast = node;
        node = source(node);
        if (!ov::is_type<ov::op::v0::Unsqueeze>(node)) {
            return std::nullopt;
        }
        unsqueeze = node;
        read.replaced.insert(read.replaced.end(), {reshape, broadcast, unsqueeze});
        node = source(node);
        skip_conversions();
    }
    std::reverse(read.conversions.begin(), read.conversions.end());

    const auto state = states.find(node.get());
    if (state == states.end()) {
        return std::nullopt;
    }
    read.state = &state->second;

    // [batch, seq, heads, head_size] with static heads and head_size, on both sides of the append.
    const auto& cache_shape = node->get_output_partial_shape(0);
    if (cache_shape.rank().is_dynamic() || cache_shape.size() != 4 || cache_shape[2].is_dynamic() ||
        cache_shape[3].is_dynamic()) {
        return std::nullopt;
    }
    read.heads = cache_shape[2].get_length();
    read.head_size = cache_shape[3].get_length();
    for (const auto& shape : {read.state->concat->get_input_partial_shape(1), read.state->past->get_partial_shape()}) {
        if (shape.rank().is_dynamic() || shape.size() != 4 || !has_static_dim(shape, 2, read.heads) ||
            !has_static_dim(shape, 3, read.head_size)) {
            return std::nullopt;
        }
    }

    // Head repetition: [batch, seq, heads, 1, head_size] -> [batch, seq, heads, repeats, head_size] ->
    // [batch, seq, heads * repeats, head_size].
    if (reshape) {
        const auto axes = constant_values(source(unsqueeze, 1));
        if (!axes || axes->size() != 1 || (axes->front() != 3 && axes->front() != -2)) {
            return std::nullopt;
        }
        if (!repeats_heads(*read.state, broadcast->output(0), reshape->output(0), read.heads, read.repeats)) {
            return std::nullopt;
        }
        read.repeated = true;
    }
    return read;
}

// A Transpose of `data` that carries the runtime info of the node producing it, as does its order Constant.
std::shared_ptr<ov::Node> swap_seq_heads(const ov::Output<ov::Node>& data) {
    const auto order = ov::op::v0::Constant::create(ov::element::i64,
                                                    ov::Shape{SWAP_SEQ_HEADS.size()},
                                                    std::vector<int64_t>(SWAP_SEQ_HEADS.begin(), SWAP_SEQ_HEADS.end()));
    auto transpose = std::make_shared<ov::op::v1::Transpose>(data, order);
    ov::copy_runtime_info(data.get_node_shared_ptr(), transpose);
    return transpose;
}

// Gives every consumer outside the state's own path the layout it was written for.
void keep_layout_for_other_consumers(const std::vector<std::shared_ptr<ov::Node>>& path) {
    for (size_t i = 0; i + 1 < path.size(); ++i) {
        std::vector<ov::Input<ov::Node>> others;
        for (const auto& target : path[i]->output(0).get_target_inputs()) {
            if (target.get_node() != path[i + 1].get()) {
                others.push_back(target);
            }
        }
        if (others.empty()) {
            continue;
        }
        const auto restored = swap_seq_heads(path[i]->output(0));
        restored->set_friendly_name(path[i]->get_friendly_name() + "/bshd");
        for (auto& target : others) {
            target.replace_source_output(restored->output(0));
        }
    }
}

// The same value as `read.transpose`, built from the [batch, heads, seq, head_size] cache.
ov::Output<ov::Node> build_read(const Read& read) {
    ov::Output<ov::Node> data = read.state->concat->output(0);
    ov::NodeVector nodes;
    const auto add = [&](const std::shared_ptr<ov::Node>& node) {
        nodes.push_back(node);
        return node->output(0);
    };
    const auto i64_constant = [](const std::vector<int64_t>& values) {
        return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
    };

    if (read.repeated) {
        // [batch, heads, 1, seq, head_size] -> [batch, heads, repeats, seq, head_size] ->
        // [batch, heads * repeats, seq, head_size]
        const auto shape = add(std::make_shared<ov::op::v3::ShapeOf>(data));
        const auto axis = i64_constant({0});
        const auto batch = add(std::make_shared<ov::op::v8::Gather>(shape, i64_constant({0}), axis));
        const auto seq = add(std::make_shared<ov::op::v8::Gather>(shape, i64_constant({2}), axis));
        const auto head_size = i64_constant({read.head_size});

        const auto unsqueezed = add(std::make_shared<ov::op::v0::Unsqueeze>(data, i64_constant({2})));
        const auto expanded_shape = add(std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{batch, i64_constant({read.heads, read.repeats}), seq, head_size},
            0));
        const auto expanded = add(std::make_shared<ov::op::v3::Broadcast>(unsqueezed, expanded_shape));
        const auto merged_shape = add(std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{batch, i64_constant({read.heads * read.repeats}), seq, head_size},
            0));
        data = add(std::make_shared<ov::op::v1::Reshape>(expanded, merged_shape, false));
    }
    for (const auto& type : read.conversions) {
        data = add(std::make_shared<ov::op::v0::Convert>(data, type));
    }
    if (nodes.empty()) {
        // The cache itself is read: it keeps its own runtime info and takes that of the ops that go away.
        auto sources = read.replaced;
        sources.push_back(read.state->concat);
        ov::copy_runtime_info(sources, read.state->concat);
    } else {
        ov::copy_runtime_info(read.replaced, nodes);
    }
    return data;
}

// What to move: the states, and the reads of them by attention.
struct Plan {
    States states;
    std::vector<Read> reads;     // each points into `states`
    std::set<ov::Node*> proven;  // the Concats of the states that are read
};

std::optional<Plan> find_plan(const std::shared_ptr<ov::Model>& model) {
    Plan plan;
    plan.states = find_states(model);
    const auto& states = plan.states;
    auto& reads = plan.reads;
    for (const auto& node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::v13::ScaledDotProductAttention>(node)) {
            continue;
        }
        std::set<ov::Node*> key_states, value_states;
        std::unordered_set<ov::Node*> visited;
        find_states_read(source(node, 1), states, visited, key_states);
        visited.clear();
        find_states_read(source(node, 2), states, visited, value_states);
        if (key_states.empty() && value_states.empty()) {
            continue;
        }

        for (const auto& [port, port_states] : {std::make_pair(1, &key_states), std::make_pair(2, &value_states)}) {
            if (port_states->size() != 1) {
                LOG_DEBUG("KV cache layout: " << node->get_friendly_name()
                                              << " does not read one key and one value state, leaving the model");
                return std::nullopt;
            }
            const auto& concat = states.at(*port_states->begin()).concat;
            const auto rank = concat->get_output_partial_shape(0).rank();
            const int64_t axis = concat->get_axis() < 0 && rank.is_static() ? concat->get_axis() + rank.get_length()
                                                                            : concat->get_axis();
            if (axis != 1) {
                LOG_DEBUG("KV cache layout: " << concat->get_friendly_name() << " appends on axis " << axis
                                              << ", leaving the model");
                return std::nullopt;
            }
            const auto read = match_read(source(node, port), states);
            if (!read || read->state->concat.get() != *port_states->begin()) {
                LOG_DEBUG("KV cache layout: cannot prove [batch, seq, heads, head_size] for the state read by "
                          << node->get_friendly_name() << ", leaving the model");
                return std::nullopt;
            }
            if (!reads.empty() && (read->heads != reads.front().heads || read->repeats != reads.front().repeats)) {
                LOG_DEBUG("KV cache layout: head counts differ between states, leaving the model");
                return std::nullopt;
            }
            reads.push_back(std::move(*read));
        }
    }
    if (reads.empty()) {
        return std::nullopt;
    }
    for (const auto& read : reads) {
        plan.proven.insert(read.state->concat.get());
    }
    if (!covers_the_cache(model, states, plan.proven)) {
        LOG_DEBUG("KV cache layout: not all of the cache can be moved, leaving the model");
        return std::nullopt;
    }
    return plan;
}

void infer_again(const std::vector<std::shared_ptr<ov::Node>>& path) {
    for (const auto& node : path) {
        node->validate_and_infer_types();
    }
}

void apply(const std::shared_ptr<ov::Model>& model, const Plan& plan) {
    for (const auto& concat : plan.proven) {
        const auto& state = plan.states.at(concat);
        const auto appended = swap_seq_heads(state.concat->input_value(1));
        appended->set_friendly_name(state.concat->get_friendly_name() + "/new_bhsd");
        state.concat->input(1).replace_source_output(appended->output(0));
        state.concat->set_axis(2);
        const auto shape = state.past->get_partial_shape();
        state.past->set_partial_shape(ov::PartialShape{shape[0], shape[2], shape[1], shape[3]});

        // The shapes from the past on are those of the old layout until inferred again, and the new reads and the
        // restored layouts are built from them.
        infer_again(state.past_path);
        infer_again(state.present_path);
        keep_layout_for_other_consumers(state.past_path);
        keep_layout_for_other_consumers(state.present_path);
    }

    std::unordered_set<ov::Node*> rebuilt;
    for (const auto& read : plan.reads) {
        if (rebuilt.insert(read.transpose.get()).second) {
            // The replacement has the Transpose's value and type, and takes over its tensor names.
            const auto value = build_read(read);
            if (value.get_node_shared_ptr() != read.state->concat) {
                value.get_node_shared_ptr()->set_friendly_name(read.transpose->get_friendly_name());
            }
            read.transpose->output(0).replace(value);
        }
    }
    model->validate_nodes_and_infer_types();
}

}  // namespace

bool ov::npuw::CanonicalizeKVCacheLayout::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(CanonicalizeKVCacheLayout);
    if (m_axes.batch != 0 || (m_axes.seq_len != 1 && m_axes.seq_len != 2)) {
        LOG_DEBUG("KV cache layout: configured axes fit neither layout, the model is left as it is");
        return false;
    }
    const auto plan = find_plan(model);
    if (!plan) {
        return false;
    }
    // Tried on a copy first: if the new graph does not validate, the model is left as it was.
    const auto copy = model->clone();
    const auto copy_plan = find_plan(copy);
    OPENVINO_ASSERT(copy_plan, "KV cache layout: the copy of the model does not match as the model does");
    apply(copy, *copy_plan);
    apply(model, *plan);

    LOG_INFO("KV cache layout: moved " << plan->proven.size()
                                       << " states from [batch, seq, heads, head_size] to [batch, heads, seq, "
                                          "head_size], heads="
                                       << plan->reads.front().heads << ", repeats=" << plan->reads.front().repeats);
    return true;
}

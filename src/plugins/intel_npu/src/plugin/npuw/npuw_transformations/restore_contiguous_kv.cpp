// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "restore_contiguous_kv.hpp"

#include <algorithm>
#include <limits>
#include <optional>
#include <set>
#include <vector>

#include "../logging.hpp"
#include "openvino/op/ops.hpp"

namespace {

using NodePtr = std::shared_ptr<ov::Node>;

template <typename T>
std::shared_ptr<T> producer(const NodePtr& node, size_t port) {
    return ov::as_type_ptr<T>(node->input_value(port).get_node_shared_ptr());
}

// True if input `port` is a constant whose elements all equal `value`.
bool is_const(const NodePtr& node, size_t port, int64_t value) {
    const auto constant = producer<ov::op::v0::Constant>(node, port);
    if (!constant) {
        return false;
    }
    const auto data = constant->cast_vector<int64_t>();
    return !data.empty() && std::all_of(data.begin(), data.end(), [value](int64_t x) {
        return x == value;
    });
}

std::optional<int64_t> scalar_of(const NodePtr& node, size_t port) {
    const auto constant = producer<ov::op::v0::Constant>(node, port);
    if (!constant || ov::shape_size(constant->get_shape()) != 1) {
        return std::nullopt;
    }
    return constant->cast_vector<int64_t>().front();
}

// reversed_index = flip(cumsum(flip(ones))) - 1, i.e. [kv_length - 1, ..., 1, 0]
bool is_reversed_index(const NodePtr& node) {
    const auto add = ov::as_type_ptr<ov::op::v1::Add>(node);
    if (!add || !is_const(add, 1, -1)) {
        return false;
    }
    const auto flip_out = producer<ov::op::v8::Slice>(add, 0);
    if (!flip_out || !is_const(flip_out, 3, -1)) {
        return false;
    }
    const auto cumsum = producer<ov::op::v0::CumSum>(flip_out, 0);
    if (!cumsum) {
        return false;
    }
    const auto flip_in = producer<ov::op::v8::Slice>(cumsum, 0);
    if (!flip_in || !is_const(flip_in, 3, -1)) {
        return false;
    }
    const auto ones = producer<ov::op::v3::Broadcast>(flip_in, 0);
    return ones && is_const(ones, 0, 1);
}

struct Distance {
    NodePtr node;
    ov::Output<ov::Node> position_ids;
    ov::Output<ov::Node> reversed_index;
};

// Add(Subtract(Unsqueeze(pos, 2), Unsqueeze(pos[:, -1:], 2)), Unsqueeze(reversed_index, 1))
std::optional<Distance> match_distance(const NodePtr& node) {
    if (!ov::as_type_ptr<ov::op::v1::Add>(node)) {
        return std::nullopt;
    }
    for (size_t offset_port = 0; offset_port < 2; ++offset_port) {
        const auto offset = producer<ov::op::v1::Subtract>(node, offset_port);
        const auto reversed = producer<ov::op::v0::Unsqueeze>(node, 1 - offset_port);
        if (!offset || !reversed || !is_const(reversed, 1, 1)) {
            continue;
        }
        const auto query = producer<ov::op::v0::Unsqueeze>(offset, 0);
        const auto last = producer<ov::op::v0::Unsqueeze>(offset, 1);
        if (!query || !last || !is_const(query, 1, 2) || !is_const(last, 1, 2)) {
            continue;
        }
        const auto last_slice = producer<ov::op::v8::Slice>(last, 0);
        if (!last_slice || scalar_of(last_slice, 1) != -1 || scalar_of(last_slice, 3) != 1) {
            continue;
        }
        const auto position_ids = query->input_value(0);
        if (!ov::as_type_ptr<ov::op::v0::Parameter>(position_ids.get_node_shared_ptr()) ||
            last_slice->input_value(0) != position_ids ||
            !is_reversed_index(reversed->input_value(0).get_node_shared_ptr())) {
            continue;
        }
        return Distance{node, position_ids, reversed->input_value(0)};
    }
    return std::nullopt;
}

ov::Output<ov::Node> make_distance(const Distance& d) {
    const auto i64 = [](int64_t value) {
        return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {value});
    };
    const auto convert = [](const ov::Output<ov::Node>& value) -> ov::Output<ov::Node> {
        return std::make_shared<ov::op::v0::Convert>(value, ov::element::i64);
    };
    const auto position_ids = convert(d.position_ids);
    const auto reversed = convert(d.reversed_index);

    const auto last_index = std::make_shared<ov::op::v8::Slice>(reversed, i64(0), i64(1), i64(1), i64(1));
    const auto slot = std::make_shared<ov::op::v1::Subtract>(last_index, reversed);  // [B, L]

    const auto seq_len = [&](const ov::Output<ov::Node>& value) {
        const auto shape = std::make_shared<ov::op::v3::ShapeOf>(value, ov::element::i64);
        return std::make_shared<ov::op::v8::Gather>(shape, i64(1), i64(0));
    };
    const auto past_size = std::make_shared<ov::op::v1::Subtract>(seq_len(reversed), seq_len(position_ids));

    // A new token at index i sits in slot past_size + i, so left-padding position_ids by past_size aligns
    // the two. Pad and Select rather than Concat: the past part is empty when the prompt is processed at
    // once. Not GatherElements: the NPU computes integer [1, N] GatherElements wrongly for even N.
    const auto pads_begin = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{i64(0), past_size->output(0)}, 0);
    const auto pads_end = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 0});
    const auto pad_value = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    const auto current_position =
        std::make_shared<ov::op::v1::Pad>(position_ids, pads_begin, pads_end, pad_value, ov::op::PadMode::CONSTANT);
    const auto is_past = std::make_shared<ov::op::v1::Less>(slot, past_size);
    const auto kv_position = std::make_shared<ov::op::v1::Select>(is_past, slot, current_position);

    const auto query = std::make_shared<ov::op::v0::Unsqueeze>(position_ids, i64(2));
    const auto key = std::make_shared<ov::op::v0::Unsqueeze>(kv_position, i64(1));
    const auto distance = std::make_shared<ov::op::v1::Subtract>(query, key);
    return std::make_shared<ov::op::v0::Convert>(distance, d.node->get_output_element_type(0));
}

struct Trim {
    std::shared_ptr<ov::op::v0::Result> result;
    std::shared_ptr<ov::op::v8::Slice> slice;
    int64_t kept = 0;
};

// Result(Slice(Concat(past, new, axis), start=-N, stop=<end>, step=1, axis))
std::optional<Trim> match_trim(const std::shared_ptr<ov::op::v0::Result>& result) {
    const auto slice = producer<ov::op::v8::Slice>(result, 0);
    if (!slice || slice->get_input_size() != 5) {
        return std::nullopt;
    }
    const auto concat = producer<ov::op::v0::Concat>(slice, 0);
    const auto start = scalar_of(slice, 1);
    const auto stop = scalar_of(slice, 2);
    const auto axis = scalar_of(slice, 4);
    if (!concat || !start || *start >= 0 || !stop || *stop < std::numeric_limits<int32_t>::max() ||
        scalar_of(slice, 3) != 1 || !axis) {
        return std::nullopt;
    }
    const auto rank = concat->get_output_partial_shape(0).rank();
    if (rank.is_dynamic() || rank.get_length() != 4) {
        return std::nullopt;
    }
    const auto normalize = [](int64_t a) {
        return a < 0 ? a + 4 : a;
    };
    if (normalize(*axis) != normalize(concat->get_axis())) {
        return std::nullopt;
    }
    return Trim{result, slice, -*start};
}

}  // namespace

bool ov::npuw::RestoreContiguousKV::run_on_model(const std::shared_ptr<ov::Model>& model) {
    m_distances = 0;
    m_trims = 0;

    std::vector<Distance> distances;
    for (const auto& node : model->get_ordered_ops()) {
        if (auto distance = match_distance(node)) {
            distances.push_back(*distance);
        }
    }
    if (distances.empty()) {
        return false;
    }

    // Windows the attention masks enforce: Less(distance, window)
    std::set<int64_t> windows;
    for (const auto& distance : distances) {
        for (const auto& input : distance.node->output(0).get_target_inputs()) {
            const auto less = ov::as_type_ptr<ov::op::v1::Less>(input.get_node()->shared_from_this());
            if (less && input.get_index() == 0) {
                if (const auto window = scalar_of(less, 1)) {
                    windows.insert(*window);
                }
            }
        }
    }

    for (const auto& distance : distances) {
        auto replacement = make_distance(distance);
        replacement.get_node_shared_ptr()->set_friendly_name(distance.node->get_friendly_name() + "/contiguous_kv");
        distance.node->output(0).replace(replacement);
        ++m_distances;
    }

    for (const auto& result : model->get_results()) {
        const auto trim = match_trim(result);
        if (!trim) {
            continue;
        }
        if (windows.count(trim->kept + 1) == 0) {
            LOG_WARN("RestoreContiguousKV: KV output keeps " << trim->kept
                                                             << " tokens, but no attention mask enforces that window");
            continue;
        }
        auto source = trim->slice->input_value(0);
        const auto names = trim->slice->output(0).get_names();
        result->input(0).replace_source_output(source);
        source.add_names(names);
        ++m_trims;
    }

    model->validate_nodes_and_infer_types();
    LOG_INFO("RestoreContiguousKV: rewrote " << m_distances << " KV distance subgraphs, removed " << m_trims
                                             << " KV window trims");
    return true;
}

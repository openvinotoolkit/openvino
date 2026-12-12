// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fully_connected_unbind_split.hpp"

#include <algorithm>
#include <functional>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/predicate.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/util/pp.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"

namespace ov::intel_gpu {
namespace {

constexpr int64_t k_min_parts = 2;
constexpr int64_t k_max_parts = 8;  // beyond this the extra launches dominate
constexpr int64_t k_min_part_size = 128;
constexpr int64_t k_part_size_multiple = 16;
constexpr int64_t k_min_saved_bytes = 1 << 20;
constexpr int64_t k_saved_to_added_ratio = 2;

std::shared_ptr<ov::op::v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

// copy_runtime_info() skips these markers; without them a later fold would undo the part's precision.
void copy_rt_info(const std::shared_ptr<ov::Node>& from, const std::shared_ptr<ov::Node>& to) {
    ov::copy_runtime_info(from, to);
    if (ov::pass::constant_folding_is_disabled(from)) {
        ov::pass::disable_constant_folding(to);
    }
    if (ov::is_keep_const_precision(from)) {
        ov::enable_keep_const_precision(to);
    }
    if (ov::is_decompression(from)) {
        ov::mark_as_decompression(to);
    }
}

std::shared_ptr<ov::Node> slice_and_fold(const ov::Output<ov::Node>& src, int64_t axis, int64_t start, int64_t stop) {
    auto slice = std::make_shared<ov::op::v8::Slice>(src, i64_const({start}), i64_const({stop}), i64_const({1}), i64_const({axis}));
    auto folded = ov::util::get_constant_from_source(slice);
    if (folded) {
        copy_rt_info(src.get_node_shared_ptr(), folded);
        // The slice is not in the weights blob.
        folded->get_rt_info().erase(ov::WeightlessCacheAttribute::get_type_info_static());
    }
    return folded;
}

// A sub-byte Slice does not constant-fold.
bool byte_wide(const ov::Output<ov::Node>& output) {
    return output.get_element_type().bitwidth() >= 8;
}

bool has_static_element_type(const ov::Output<ov::Node>& output) {
    return output.get_element_type().is_static();
}

// A bias, scale or zero point each part can take: a Placeholder, a scalar, or a static tensor to slice. A non-scalar
// one must be constant-foldable as a whole: otherwise an individual part could fold and leave the wide FC alive.
bool sliceable_param(const ov::Output<ov::Node>& output) {
    if (ov::is_type<op::Placeholder>(output.get_node())) {
        return true;
    }
    if (!output.get_partial_shape().is_static()) {
        return false;
    }
    if (ov::shape_size(output.get_shape()) == 1) {
        return true;
    }
    return byte_wide(output) && ov::util::get_constant_from_source(output) != nullptr;
}

// Dead readers (e.g. an unused second Convert) are common; a second live one would keep the full weight alive.
bool at_most_one_live_reader(const ov::Output<ov::Node>& output) {
    size_t live = 0;
    for (const auto& input : output.get_target_inputs()) {
        auto* const reader = input.get_node();
        const auto outputs = reader->outputs();
        const bool read_back = std::any_of(outputs.begin(), outputs.end(), [](const ov::Output<ov::Node>& out) {
            return !out.get_target_inputs().empty();
        });
        const bool is_live = ov::op::util::is_output(reader) || ov::op::util::is_sink(reader) || read_back;
        live += is_live ? size_t{1} : size_t{0};
    }
    return live <= 1;
}

// What the Gathers read -- the Reshape, or a Transpose that is its only reader -- and that tensor's axis order in
// Reshape coordinates.
struct Block {
    ov::Output<ov::Node> gathered;
    std::vector<int64_t> order;
};

std::optional<Block> read_block(const ov::Output<ov::Node>& reshape) {
    // PartialShape::size() asserts on a dynamic rank, so nothing may be measured before this guard.
    if (!reshape.get_partial_shape().is_static()) {
        return std::nullopt;
    }
    Block block{reshape, std::vector<int64_t>(reshape.get_partial_shape().size())};
    std::iota(block.order.begin(), block.order.end(), 0);
    const auto readers = reshape.get_target_inputs();
    if (readers.size() == 1 && ov::is_type<ov::op::v1::Transpose>(readers.begin()->get_node())) {
        auto* const transpose = readers.begin()->get_node();
        auto* const order = ov::as_type<ov::op::v0::Constant>(transpose->get_input_node_ptr(1));
        if (!order || ov::shape_size(order->get_shape()) != block.order.size()) {
            return std::nullopt;
        }
        block = {transpose->output(0), order->cast_vector<int64_t>()};
    }
    return block;
}

// The part one Gather takes: its axis, the Reshape axis that is, the normalised index and the split geometry.
struct Part {
    int64_t gather_axis;
    int64_t axis;
    int64_t index;
    int64_t num_parts;  // P = shape[axis]
    int64_t size;       // R = prod(shape[axis + 1:])
};

// The split a block describes: the axis it cuts, the number of parts and the part size.
struct Split {
    int64_t axis;
    int64_t num_parts;
    int64_t size;
};

std::optional<Part> read_part(const ov::Node& gather, const ov::Shape& shape, const std::vector<int64_t>& order) {
    auto* const index = ov::as_type<ov::op::v0::Constant>(gather.get_input_node_ptr(1));
    auto* const axis = ov::as_type<ov::op::v0::Constant>(gather.get_input_node_ptr(2));
    // A one-element index whose rank is 2 or more makes the canonical Gather gain a dim the part replacement cannot
    // reproduce, so only scalar and rank-1 singleton indices are accepted.
    if (!index || !axis || ov::shape_size(index->get_shape()) != 1 || ov::shape_size(axis->get_shape()) != 1 || index->get_shape().size() > 1 ||
        axis->get_shape().size() > 1 || !index->get_element_type().is_integral() || !axis->get_element_type().is_integral()) {
        return std::nullopt;
    }
    const auto rank = static_cast<int64_t>(shape.size());
    const auto axis_value = axis->cast_vector<int64_t>()[0];
    if (!ov::util::is_axis_valid(axis_value, rank)) {
        return std::nullopt;
    }
    const auto gather_axis = static_cast<int64_t>(ov::util::normalize_axis(axis_value, rank));
    const auto split_axis = order[static_cast<size_t>(gather_axis)];
    const auto num_parts = static_cast<int64_t>(shape[static_cast<size_t>(split_axis)]);
    const auto index_value = index->cast_vector<int64_t>()[0];
    if (index_value < -num_parts || index_value >= num_parts) {
        return std::nullopt;
    }
    return Part{gather_axis,
                split_axis,
                ov::util::normalize(index_value, num_parts),
                num_parts,
                static_cast<int64_t>(ov::shape_size(shape.begin() + split_axis + 1, shape.end()))};
}

// Every reader has to take a distinct whole part along one axis: a reader left behind would keep the wide FC alive.
std::optional<Split> read_split(const ov::Output<ov::Node>& reshape, const std::function<bool(const std::shared_ptr<const ov::Node>&)>& veto) {
    const auto& source_shape = reshape.get_node()->get_input_partial_shape(0);
    if (!reshape.get_partial_shape().is_static() || !source_shape.is_static() || source_shape.size() == 0) {
        return std::nullopt;
    }
    const auto block = read_block(reshape);
    if (!block) {
        return std::nullopt;
    }
    const auto shape = reshape.get_shape();
    std::optional<Part> first;
    std::vector<int64_t> taken;
    for (const auto& input : block->gathered.get_target_inputs()) {
        auto* const gather = input.get_node();
        if (!ov::is_type<ov::op::v8::Gather>(gather) || veto(gather->shared_from_this())) {
            return std::nullopt;
        }
        const auto part = read_part(*gather, shape, block->order);
        if (!part || (first && part->axis != first->axis) || std::find(taken.begin(), taken.end(), part->index) != taken.end()) {
            return std::nullopt;
        }
        first = first ? first : part;
        taken.push_back(part->index);
    }
    // The split axis and the dims after it must be exactly the FC's N, so the dims before it only group rows.
    if (!first || first->num_parts < k_min_parts || first->num_parts > k_max_parts ||
        first->num_parts * first->size != source_shape[source_shape.size() - 1].get_length() || first->size < k_min_part_size ||
        first->size % k_part_size_multiple != 0) {
        return std::nullopt;
    }
    return Split{first->axis, first->num_parts, first->size};
}

// The FullyConnected whose output this block re-slices; the bias Add is optional and, being commutative, may hold the FC
// in either operand.
const op::FullyConnected* fc_behind_block(const ov::Output<ov::Node>& reshape) {
    const ov::Node* const source = reshape.get_node()->get_input_node_ptr(0);
    if (!ov::is_type<ov::op::v1::Add>(source)) {
        return ov::as_type<const op::FullyConnected>(source);  // null when the FC pattern does not apply
    }
    for (size_t port = 0; port < source->get_input_size(); ++port) {
        if (const auto* const fc = ov::as_type<const op::FullyConnected>(source->get_input_node_ptr(port))) {
            return fc;
        }
    }
    return nullptr;
}

// Writing and re-reading the wide output is saved; the activation is read P - 1 more times instead.
bool traffic_worthwhile(const ov::Output<ov::Node>& reshape, const Split& split) {
    const auto* const fc = fc_behind_block(reshape);
    if (!fc) {
        return false;
    }
    const auto& fc_shape = fc->get_output_partial_shape(0);
    const auto& weight_shape = fc->get_input_partial_shape(1);
    const auto& activation_shape = fc->get_input_partial_shape(0);
    // fc_weight_dims() asserts on a dynamic rank and get_length() on a dynamic dim.
    if (!fc_shape.is_static() || !weight_shape.is_static() || weight_shape.size() < 2 || !activation_shape.is_static() ||
        !fc->get_output_element_type(0).is_static() || !fc->get_input_element_type(0).is_static()) {
        return false;
    }
    const auto weight_dims = op::fc_weight_dims(weight_shape, fc->get_weights_layout());
    const int64_t n_size = weight_dims.N.get_length();
    const int64_t k_size = weight_dims.K.get_length();
    if (n_size <= 0 || k_size <= 0) {
        return false;
    }
    const int64_t rows = static_cast<int64_t>(ov::shape_size(fc_shape.to_shape())) / n_size;
    const int64_t saved = 2 * rows * n_size * static_cast<int64_t>(fc->get_output_element_type(0).size());
    const int64_t added = (split.num_parts - 1) * rows * k_size * static_cast<int64_t>(fc->get_input_element_type(0).size());
    return saved >= k_saved_to_added_ratio * added && saved >= k_min_saved_bytes;
}

// A numpy-broadcast bias is per-channel only as [..., 1, N]; [N, 1] is per-row. The last axis, when it holds all N values.
int64_t bias_n_axis(const ov::Output<ov::Node>& bias, int64_t n_size) {
    const auto& dims = bias.get_shape();
    const bool trailing = !dims.empty() && static_cast<int64_t>(ov::shape_size(dims)) == n_size && static_cast<int64_t>(dims.back()) == n_size;
    return trailing ? static_cast<int64_t>(dims.size()) - 1 : -1;
}

// An Add bias is either scalar or [..., 1, N] (trailing-channel); [N, 1] is per-row and must not match.
bool trailing_channel_or_scalar(const ov::Output<ov::Node>& output) {
    const auto& partial_shape = output.get_partial_shape();
    if (!partial_shape.is_static()) {
        return false;
    }
    const auto shape = partial_shape.to_shape();
    return ov::shape_size(shape) == 1 || (!shape.empty() && ov::shape_size(shape) == shape.back() && byte_wide(output));
}

// The bias Add (FC and Constant in either operand order) adds a scalar or exactly the FC's N channels.
bool bias_add_sliceable(const ov::Output<ov::Node>& output) {
    const auto* const add = ov::as_type<const ov::op::v1::Add>(output.get_node());
    if (!add) {
        return false;
    }
    const op::FullyConnected* fc = nullptr;
    std::optional<ov::Output<ov::Node>> bias;
    for (size_t port = 0; port < add->get_input_size(); ++port) {
        const auto* const source = add->get_input_node_ptr(port);
        if (const auto* const fc_source = ov::as_type<const op::FullyConnected>(source)) {
            fc = fc_source;
        } else if (ov::is_type<ov::op::v0::Constant>(source)) {
            bias = add->input_value(port);
        }
    }
    if (!fc || !bias) {
        return false;
    }
    const auto& weight_shape = fc->get_input_partial_shape(1);
    if (!weight_shape.is_static() || weight_shape.size() < 2 || !bias->get_partial_shape().is_static()) {
        return false;
    }
    const int64_t n_size = op::fc_weight_dims(weight_shape, fc->get_weights_layout()).N.get_length();
    return ov::shape_size(bias->get_shape()) == 1 || bias_n_axis(*bias, n_size) >= 0;
}

// N-axis of every FC parameter input (bias, scale, zero point); -1 = scalar or Placeholder, shared by all parts.
// Returns nullopt as soon as one parameter cannot be cut along N.
std::optional<std::vector<int64_t>> param_n_axes(const op::FullyConnected* fc) {
    const auto& weight_shape = fc->get_input_partial_shape(1);
    if (!weight_shape.is_static() || weight_shape.size() < 2) {
        return std::nullopt;
    }
    const int64_t n_size = op::fc_weight_dims(weight_shape, fc->get_weights_layout()).N.get_length();
    const auto* const compressed = ov::as_type<const op::FullyConnectedCompressed>(fc);
    std::vector<int64_t> axes;
    for (size_t port = 2; port < fc->get_input_size(); ++port) {
        if (ov::is_type<op::Placeholder>(fc->get_input_node_ptr(port))) {
            axes.push_back(-1);
            continue;
        }
        const auto& partial_shape = fc->get_input_partial_shape(port);
        if (!partial_shape.is_static()) {
            return std::nullopt;
        }
        const auto shape = partial_shape.to_shape();
        if (ov::shape_size(shape) == 1) {
            axes.push_back(-1);
            continue;
        }
        const auto last = static_cast<int64_t>(shape.size()) - 1;
        int64_t axis = -1;
        if (port == 2) {
            axis = bias_n_axis(fc->input_value(port), n_size);
        } else if (compressed && port == 3) {  // scale: [N, groups] when transposed, else [groups, N]
            axis = compressed->get_transpose_b_scale() ? 0 : last;
        } else if (compressed && port == 4) {  // zero point, laid out like the scale
            axis = compressed->get_transpose_b_zp() ? 0 : last;
        } else {
            return std::nullopt;
        }
        if (axis < 0 || axis > last || static_cast<int64_t>(shape[static_cast<size_t>(axis)]) != n_size) {
            return std::nullopt;
        }
        axes.push_back(axis);
    }
    return axes;
}

}  // namespace

FullyConnectedUnbindSplit::FullyConnectedUnbindSplit() {
    using namespace ov::pass::pattern;
    using ov::pass::operator|;

    auto weight_const_m = wrap_type<ov::op::v0::Constant>({}, rank_equals(2) && byte_wide && at_most_one_live_reader);
    auto weight_m = optional<ov::op::v0::Convert>({weight_const_m}, at_most_one_live_reader);
    auto activation_m = any_input(has_static_shape() && has_static_element_type);
    // Inputs 2..4 are bias, scale and zero point; each port needs its own pattern node. The 6+ input forms carry
    // activation-side parameters that are not sliced along N.
    const auto params_sliceable = ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& output) {
            const auto* const fc = ov::as_type<const op::FullyConnected>(output.get_node());
            return fc != nullptr && param_n_axes(fc).has_value();
        },
        "params_sliceable");
    const auto fc_with_inputs = [&](size_t count) {
        ov::OutputVector inputs{activation_m, weight_m};
        while (inputs.size() < count) {
            inputs.push_back(any_input(sliceable_param));
        }
        return wrap_type<op::FullyConnected>(inputs, consumers_count(1) && has_static_element_type && params_sliceable);
    };
    auto fc_m = fc_with_inputs(3) | fc_with_inputs(4) | fc_with_inputs(5);
    auto bias_const_m = wrap_type<ov::op::v0::Constant>({}, ov::pass::pattern::op::Predicate(trailing_channel_or_scalar, "trailing_channel_or_scalar"));
    auto bias_add_m = optional<ov::op::v1::Add>({fc_m, bias_const_m},
                                                consumers_count(1) && ov::pass::pattern::op::Predicate(bias_add_sliceable, "bias_add_sliceable"),
                                                {{"auto_broadcast", "numpy"}});
    const auto splittable = ov::pass::pattern::op::Predicate(
        [OV_CAPTURE_CPY_AND_THIS](const ov::Output<ov::Node>& output) {
            return read_split(output,
                              [this](const std::shared_ptr<const ov::Node>& node) {
                                  return transformation_callback(node);
                              })
                .has_value();
        },
        "splittable_block");
    const auto worthwhile = ov::pass::pattern::op::Predicate(
        [](const ov::Output<ov::Node>& output) {
            const auto split = read_split(output, [](const std::shared_ptr<const ov::Node>&) {
                return false;
            });
            return split.has_value() && traffic_worthwhile(output, *split);
        },
        "traffic_worthwhile");
    auto reshape_m = wrap_type<ov::op::v1::Reshape>({bias_add_m, wrap_const()}, splittable && worthwhile);
    auto transpose_m = optional<ov::op::v1::Transpose>({reshape_m, wrap_const()});
    auto gather_m = wrap_type<ov::op::v8::Gather>({transpose_m, wrap_const(), wrap_const()});

    ov::matcher_pass_callback callback = [=](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        const auto gather = m.get_match_root();
        const auto reshape = pattern_map.at(reshape_m);
        const auto shape = reshape.get_shape();
        const auto block = read_block(reshape);
        OPENVINO_ASSERT(block, "FullyConnectedUnbindSplit: unexpected match");
        const auto part = read_part(*gather, shape, block->order);
        const auto fc = ov::as_type_ptr<op::FullyConnected>(pattern_map.at(fc_m).get_node_shared_ptr());
        const auto fc_compressed = ov::as_type_ptr<op::FullyConnectedCompressed>(fc);
        const auto axes = param_n_axes(fc.get());
        OPENVINO_ASSERT(part && fc && (fc_compressed || fc->get_input_size() == 3) && axes, "FullyConnectedUnbindSplit: unexpected match");
        const int64_t n_size = op::fc_weight_dims(fc->get_input_partial_shape(1), fc->get_weights_layout()).N.get_length();

        // A scalar is shared by all parts; otherwise `n_axis` must hold exactly N and is cut to this part's block.
        const auto suffix = "_unbind_part" + std::to_string(part->index);
        const auto cut = [&](const ov::Output<ov::Node>& source, int64_t n_axis) -> std::optional<ov::Output<ov::Node>> {
            const auto& dims = source.get_shape();
            if (ov::shape_size(dims) == 1) {
                return source;
            }
            if (n_axis < 0 || n_axis >= static_cast<int64_t>(dims.size()) || static_cast<int64_t>(dims[static_cast<size_t>(n_axis)]) != n_size) {
                return std::nullopt;
            }
            const auto start = part->index * part->size;
            const auto folded = slice_and_fold(source, n_axis, start, start + part->size);
            if (!folded) {
                return std::nullopt;
            }
            folded->set_friendly_name(source.get_node()->get_friendly_name() + suffix);
            return folded->output(0);
        };

        auto new_inputs = fc->input_values();
        const auto weight_part = cut(pattern_map.at(weight_const_m), fc->get_weights_layout() == op::FcWeightsLayout::NK ? 0 : 1);
        if (!weight_part) {
            return false;
        }
        new_inputs[1] = *weight_part;
        if (pattern_map.count(weight_m)) {
            const auto convert = pattern_map.at(weight_m).get_node_shared_ptr();
            const auto part_convert = convert->clone_with_new_inputs({*weight_part});
            part_convert->set_friendly_name(convert->get_friendly_name() + suffix);
            copy_rt_info(convert, part_convert);
            new_inputs[1] = part_convert;
        }
        for (size_t port = 2; port < new_inputs.size(); ++port) {
            auto& input = new_inputs[port];
            if (ov::is_type<op::Placeholder>(input.get_node())) {
                auto placeholder = std::make_shared<op::Placeholder>();
                ov::copy_runtime_info(input.get_node_shared_ptr(), placeholder);
                input = placeholder;
                continue;
            }
            const auto input_part = cut(input, (*axes)[port - 2]);
            if (!input_part) {
                return false;
            }
            input = *input_part;
        }

        auto new_fc = fc->clone_with_new_inputs(new_inputs);
        new_fc->set_friendly_name(fc->get_friendly_name() + suffix);
        ov::copy_runtime_info(fc, new_fc);
        ov::Output<ov::Node> output = new_fc;
        if (pattern_map.count(bias_add_m)) {
            const auto add = pattern_map.at(bias_add_m).get_node_shared_ptr();
            const auto bias = pattern_map.at(bias_const_m);
            const auto bias_part = cut(bias, bias_n_axis(bias, n_size));
            if (!bias_part) {
                return false;
            }
            auto add_inputs = add->input_values();
            for (auto& operand : add_inputs) {
                operand = operand == bias ? *bias_part : output;
            }
            auto new_add = add->clone_with_new_inputs(add_inputs);
            new_add->set_friendly_name(add->get_friendly_name() + suffix);
            ov::copy_runtime_info(add, new_add);
            output = new_add;
        }

        // The part is the Reshape shape without the split axis (kept as 1 if the Gather keeps it), transposed like
        // the block.
        std::vector<int64_t> part_shape(shape.begin(), shape.end());
        auto order = block->order;
        part_shape[static_cast<size_t>(part->axis)] = 1;
        if (gather->get_output_partial_shape(0).size() < shape.size()) {
            part_shape.erase(part_shape.begin() + part->axis);
            order.erase(order.begin() + part->gather_axis);
            for (auto& axis : order) {
                if (axis > part->axis) {
                    --axis;
                }
            }
        }
        ov::NodeVector new_nodes{i64_const(part_shape)};
        new_nodes.push_back(std::make_shared<ov::op::v1::Reshape>(output, new_nodes.back(), false));
        if (!std::is_sorted(order.begin(), order.end())) {
            new_nodes.back()->set_friendly_name(reshape.get_node()->get_friendly_name() + suffix);
            new_nodes.push_back(i64_const(order));
            new_nodes.push_back(std::make_shared<ov::op::v1::Transpose>(new_nodes[1], new_nodes.back()));
        }
        const auto result = new_nodes.back();
        result->set_friendly_name(gather->get_friendly_name());
        ov::copy_runtime_info({reshape.get_node_shared_ptr(), block->gathered.get_node_shared_ptr(), gather}, new_nodes);
        ov::replace_node(gather, result);
        return true;
    };

    this->register_matcher(std::make_shared<Matcher>(gather_m, "FullyConnectedUnbindSplit"), callback);
}

}  // namespace ov::intel_gpu

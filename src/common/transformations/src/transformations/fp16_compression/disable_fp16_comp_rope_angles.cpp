// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/disable_fp16_comp_rope_angles.hpp"

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <unordered_set>

#include "itt.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/einsum.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/normalize_l2.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/binary_elementwise_arithmetic.hpp"
#include "openvino/op/util/broadcast_base.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "openvino/op/util/shape_of_base.hpp"
#include "openvino/op/util/squeeze_base.hpp"
#include "openvino/op/util/unary_elementwise_arithmetic.hpp"
#include "openvino/op/variadic_split.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/rt_info/precision_boundary.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v4 = ov::op::v4;
namespace v7 = ov::op::v7;
namespace v8 = ov::op::v8;

namespace {

// One angle table to keep in f32: the Sin or Cos, the nodes from the positions to its input, and the producers of the
// frequencies and of float positions (see collect_producers)
struct AngleChain {
    std::shared_ptr<ov::Node> trig;
    std::vector<std::shared_ptr<ov::Node>> nodes;
    std::vector<std::shared_ptr<ov::Node>> producers;
    // an angle operation of the table has no integer positions
    bool float_positions = false;
};

// a Constant, or its decompression Convert (e.g. f16 -> f32)
bool is_constant(const ov::Output<ov::Node>& output) {
    const auto node = output.get_node();
    return ov::is_type<v0::Constant>(node) ||
           (ov::is_type<v0::Convert>(node) && ov::is_type<v0::Constant>(node->get_input_node_ptr(0)) &&
            node->get_input_element_type(0).is_real());
}

// the seed of MarkFloatingPointRange
bool is_float_range(const ov::Node* node) {
    return ov::is_type<v4::Range>(node) && node->get_output_element_type(0).is_real();
}

// moves or replicates its first input (the data) without computing on it
bool is_shape_op(const std::shared_ptr<ov::Node>& node) {
    if (ov::is_type<v0::Convert>(node)) {
        return node->get_input_element_type(0) == node->get_output_element_type(0) && !ov::is_precision_boundary(node);
    }
    return ov::is_type_any_of<v1::Reshape,
                              v0::Unsqueeze,
                              ov::op::util::SqueezeBase,
                              v1::Transpose,
                              ov::op::util::BroadcastBase>(node);
}

bool is_angle_op(const std::shared_ptr<ov::Node>& node) {
    return ov::is_type_any_of<v0::MatMul, v1::Multiply, v7::Einsum>(node) && node->get_input_size() == 2 &&
           node->get_output_element_type(0) == ov::element::f32;
}

// For an Add, Subtract, Multiply or Divide with one Constant input, the index of its other input
std::optional<size_t> constant_op_data_input(const std::shared_ptr<ov::Node>& node) {
    if (!ov::is_type_any_of<v1::Add, v1::Subtract, v1::Multiply, v1::Divide>(node)) {
        return std::nullopt;
    }
    const bool first = is_constant(node->input_value(0)), second = is_constant(node->input_value(1));
    if (first == second) {
        return std::nullopt;
    }
    return first ? 1 : 0;
}

// Follows the shape operations from an input of an angle operation up to the Convert of integer positions to f32, and
// appends them with the Convert to nodes. Returns false, appending nothing, when there is no such Convert.
bool collect_integer_positions(const ov::Output<ov::Node>& input, std::vector<std::shared_ptr<ov::Node>>& nodes) {
    std::vector<std::shared_ptr<ov::Node>> path;
    auto node = input.get_node_shared_ptr();
    while (is_shape_op(node)) {
        path.push_back(node);
        node = node->get_input_node_shared_ptr(0);
    }
    if (!ov::is_type<v0::Convert>(node) || !node->get_input_element_type(0).is_integral_number() ||
        node->get_output_element_type(0) != ov::element::f32) {
        return false;
    }
    path.push_back(node);
    nodes.insert(nodes.end(), path.begin(), path.end());
    return true;
}

// The frequencies are kept in f32 by the upward propagation of the marks through Constants, Broadcasts and elementwise
// operations, which stops at a Select or a Gather: e.g. Phi-3 LongRoPE selects long or short scaling factors with
// torch.where. Collects the producers of the frequencies (and of float positions) when their floating-point inputs all
// come from leaves through Convert, Select, Gather, Concat, shape or elementwise operations, so that they are marked
// with the chain. The walk follows the floating-point inputs only (not a condition, indices or a target shape), so a
// Convert of integers is a producer whose input is not followed. The leaves are not returned:
//  - Parameters and ReadValues are not converted by the marks;
//  - precision boundaries read a marked node;
//  - a float Range is marked by MarkFloatingPointRange;
//  - Constants and their decompression Converts are left to the upward propagation of the marks in ConvertPrecision,
//    which marks them after the downward one: marking them here would spread a mark set by this pass to the other
//    consumers of a shared Constant.
// Returns no producer when the walk meets another operation.
std::vector<std::shared_ptr<ov::Node>> collect_producers(const ov::Output<ov::Node>& output) {
    std::vector<std::shared_ptr<ov::Node>> nodes;
    std::unordered_set<ov::Node*> visited;
    std::vector<ov::Output<ov::Node>> to_visit{output};
    while (!to_visit.empty()) {
        const auto current = to_visit.back();
        to_visit.pop_back();
        const auto node = current.get_node_shared_ptr();
        if (!visited.insert(node.get()).second) {
            continue;
        }
        if (is_constant(current) || ov::is_precision_boundary(node) || is_float_range(node.get()) ||
            ov::is_type_any_of<v0::Parameter, ov::op::util::ReadValueBase>(node)) {
            continue;
        }
        if (!ov::is_type_any_of<v0::Convert,
                                v1::Select,
                                ov::op::util::GatherBase,
                                v0::Concat,
                                v1::Reshape,
                                v0::Unsqueeze,
                                ov::op::util::SqueezeBase,
                                v1::Transpose,
                                ov::op::util::BroadcastBase,
                                ov::op::util::BinaryElementwiseArithmetic,
                                ov::op::util::UnaryElementwiseArithmetic>(node)) {
            return {};
        }
        nodes.push_back(node);
        for (const auto& input : node->input_values()) {
            if (input.get_element_type().is_real()) {
                to_visit.push_back(input);
            }
        }
    }
    return nodes;
}

// Follows the table from the input of the Sin/Cos up to the angle operations (MatMul, Multiply or Einsum) through
// shape operations, Concats whose every input leads to angles, and constant scales and offsets (an Add, Subtract,
// Multiply or Divide with a Constant, e.g. 2 * pi * (coords @ G) in SAM or the LTX-Video offset). A Multiply with a
// Constant is the angle operation itself when its other input does not lead to angles (positions * inv_freq). The
// positions are integer when an input of the angle operation is a Convert of integers to f32 behind shape operations;
// the other input is then the frequencies. Otherwise the positions are float, and both inputs are walked as producers.
bool collect_table(const std::shared_ptr<ov::Node>& node, AngleChain& chain, std::unordered_set<ov::Node*>& visited) {
    if (!visited.insert(node.get()).second) {
        return true;
    }
    chain.nodes.push_back(node);
    if (ov::is_type<v0::Concat>(node)) {
        for (const auto& input : node->input_values()) {
            if (!collect_table(input.get_node_shared_ptr(), chain, visited)) {
                return false;
            }
        }
        return true;
    }
    if (is_shape_op(node)) {
        return collect_table(node->get_input_node_shared_ptr(0), chain, visited);
    }
    if (const auto data_input = constant_op_data_input(node)) {
        auto attempt = chain;
        auto attempt_visited = visited;
        if (collect_table(node->get_input_node_shared_ptr(*data_input), attempt, attempt_visited)) {
            chain = std::move(attempt);
            visited = std::move(attempt_visited);
            return true;
        }
    }
    if (!is_angle_op(node)) {
        return false;
    }
    size_t positions_input = node->get_input_size();
    for (size_t i = 0; i < node->get_input_size() && positions_input == node->get_input_size(); ++i) {
        if (collect_integer_positions(node->input_value(i), chain.nodes)) {
            positions_input = i;
        }
    }
    chain.float_positions |= positions_input == node->get_input_size();
    for (size_t i = 0; i < node->get_input_size(); ++i) {
        if (i != positions_input) {
            const auto producers = collect_producers(node->input_value(i));
            chain.producers.insert(chain.producers.end(), producers.begin(), producers.end());
        }
    }
    return true;
}

// the node reached from the input of the Sin/Cos through shape operations
ov::Node* table_root(const std::shared_ptr<ov::Node>& trig) {
    auto node = trig->get_input_node_shared_ptr(0);
    while (is_shape_op(node)) {
        node = node->get_input_node_shared_ptr(0);
    }
    return node.get();
}

// The nodes that MarkSugraphsToKeepInMixedPrecision keeps in f32 from the float Ranges: MarkFloatingPointRange marks
// each float Range and the Convert, Reshape, Squeeze and Unsqueeze directly behind it, then PropagateDownMark marks
// every consumer in propagate_through_ops (Convert and Constant excepted: the downward propagation stops at a Convert)
// that reads a marked node.
std::unordered_set<ov::Node*> float_range_reach(const std::shared_ptr<ov::Model>& model) {
    std::unordered_set<ov::Node*> reach, range_path;
    std::vector<ov::Node*> to_visit;
    for (const auto& node : model->get_ordered_ops()) {
        if (is_float_range(node.get())) {
            reach.insert(node.get());
            range_path.insert(node.get());
            to_visit.push_back(node.get());
        }
    }
    while (!to_visit.empty()) {
        const auto node = to_visit.back();
        to_visit.pop_back();
        for (const auto& output : node->outputs()) {
            if (!output.get_element_type().is_real()) {
                continue;
            }
            for (const auto& input : output.get_target_inputs()) {
                const auto consumer = input.get_node();
                const bool on_range_path =
                    range_path.count(node) &&
                    ov::is_type_any_of<v0::Convert, v1::Reshape, v0::Squeeze, v0::Unsqueeze>(consumer);
                const bool propagated = ov::is_type_any_of<v0::Squeeze,
                                                           v0::Unsqueeze,
                                                           v1::Reshape,
                                                           ov::op::util::BroadcastBase,
                                                           ov::op::util::BinaryElementwiseArithmetic,
                                                           ov::op::util::UnaryElementwiseArithmetic,
                                                           ov::op::v6::MVN,
                                                           v0::MVN,
                                                           v0::NormalizeL2,
                                                           v1::StridedSlice,
                                                           v1::ReduceSum,
                                                           v1::ReduceMean,
                                                           v8::Slice,
                                                           v1::VariadicSplit,
                                                           v1::Split,
                                                           v0::Concat,
                                                           v0::Tile>(consumer);
                if (on_range_path) {
                    range_path.insert(consumer);
                }
                if ((on_range_path || propagated) && reach.insert(consumer).second) {
                    to_visit.push_back(consumer);
                }
            }
        }
    }
    return reach;
}

// Inserts a Convert keeping the type, marked as a precision boundary, between a node kept in f32 and each of its
// consumers that is not: see the class description. One Convert per consumer: the marks propagated up from a precision
// sensitive consumer through its Convert do not reach the other consumers. PR #38368 proposes a similar boundary (one
// per Sin/Cos, untagged) for GPU DisableFP16CompForDirectMultiplySinCos: to be shared when the passes are merged.
bool insert_boundaries(const std::shared_ptr<ov::Node>& node, const std::unordered_set<ov::Node*>& kept) {
    bool inserted = false;
    for (const auto& output : node->outputs()) {
        for (auto input : output.get_target_inputs()) {
            const auto consumer = input.get_node()->shared_from_this();
            if (kept.count(consumer.get()) ||
                ov::is_type_any_of<v0::Result, v0::Convert, ov::op::util::ShapeOfBase>(consumer) ||
                ov::is_conversion_disabled(consumer, ov::element::f32, ov::element::f16)) {
                continue;
            }
            const auto boundary = std::make_shared<v0::Convert>(output, output.get_element_type());
            // deterministic: independent of the order of the consumers
            boundary->set_friendly_name(node->get_friendly_name() + "/rope_angle_boundary/" +
                                        consumer->get_friendly_name() + ":" + std::to_string(input.get_index()));
            ov::copy_runtime_info(node, boundary);
            ov::mark_as_precision_boundary(boundary);
            input.replace_source_output(boundary);
            inserted = true;
        }
    }
    return inserted;
}

// Inserts a Convert keeping the type, not marked, between a node kept in f32 and each of its floating-point producers
// through which the upward propagation of the marks in ConvertPrecision would continue (e.g. a LayerNorm feeding the
// angle MatMul of float positions): that propagation stops at a Convert that does not read a Constant. None is needed
// for a producer that is kept, already marked, or kept in f32 from a float Range (reach), nor for a Constant (meant to
// be kept in f32 with its consumer), a Parameter, a ReadValue or a Convert (the propagation does not go through them).
bool insert_stops(const std::shared_ptr<ov::Node>& node,
                  const std::unordered_set<ov::Node*>& kept,
                  const std::unordered_set<ov::Node*>& reach) {
    bool inserted = false;
    for (auto input : node->inputs()) {
        const auto producer = input.get_source_output();
        const auto producer_node = producer.get_node_shared_ptr();
        if (!producer.get_element_type().is_real() || kept.count(producer_node.get()) ||
            reach.count(producer_node.get()) || ov::is_conversion_disabled(producer_node, ov::element::f16) ||
            ov::is_type_any_of<v0::Constant, v0::Convert, v0::Parameter, ov::op::util::ReadValueBase>(producer_node)) {
            continue;
        }
        const auto stop = std::make_shared<v0::Convert>(producer, producer.get_element_type());
        stop->set_friendly_name(node->get_friendly_name() + "/rope_angle_stop:" + std::to_string(input.get_index()));
        ov::copy_runtime_info(node, stop);
        input.replace_source_output(stop);
        inserted = true;
    }
    return inserted;
}

}  // namespace

ov::pass::DisableFP16CompForRopeAngles::DisableFP16CompForRopeAngles(bool bound_marks) : m_bound_marks(bound_marks) {}

bool ov::pass::DisableFP16CompForRopeAngles::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(DisableFP16CompForRopeAngles);

    bool is_changed = false;
    std::vector<AngleChain> chains;
    // the Sin and Cos types reading each table root, for the Sin/Cos pair of float positions
    std::unordered_map<ov::Node*, std::unordered_set<const ov::DiscreteTypeInfo*>> root_trigs;
    for (const auto& node : model->get_ordered_ops()) {
        // the bodies of If, Loop and TensorIterator are separate models, which ConvertPrecision converts too
        const auto multi_subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node);
        if (multi_subgraph && multi_subgraph->get_transformations_allowed()) {
            is_changed |= ov::op::util::process_subgraph(*this, node);
        }
        if (!ov::is_type_any_of<v0::Sin, v0::Cos>(node) || node->get_output_element_type(0) != element::f32) {
            continue;
        }
        root_trigs[table_root(node)].insert(&node->get_type_info());
        if (transformation_callback(node)) {
            continue;
        }
        AngleChain chain{node, {}, {}};
        std::unordered_set<ov::Node*> visited;
        if (collect_table(node->get_input_node_shared_ptr(0), chain, visited)) {
            chains.push_back(std::move(chain));
        }
    }
    // A Sin alone (or a Cos alone) of float values is an activation, e.g. Snake: x + sin(a * x)^2 / a
    chains.erase(std::remove_if(chains.begin(),
                                chains.end(),
                                [&](const AngleChain& chain) {
                                    return chain.float_positions && root_trigs[table_root(chain.trig)].size() < 2;
                                }),
                 chains.end());

    // Mark the chains and their producers, then bound them: ConvertPrecision would otherwise propagate the marks down
    // to their other consumers, and up to their other producers.
    std::unordered_set<ov::Node*> kept;
    std::vector<std::shared_ptr<ov::Node>> kept_nodes;
    const auto keep = [&](const std::shared_ptr<ov::Node>& node) {
        if (kept.insert(node.get()).second) {
            kept_nodes.push_back(node);
            ov::disable_conversion(node, element::f16);
        }
    };
    for (const auto& chain : chains) {
        std::for_each(chain.nodes.begin(), chain.nodes.end(), keep);
        std::for_each(chain.producers.begin(), chain.producers.end(), keep);
        keep(chain.trig);
    }
    if (!m_bound_marks) {
        return is_changed;
    }
    // Only the insertion of Converts changes the graph, the marks are rt_info. A node that
    // MarkSugraphsToKeepInMixedPrecision keeps in f32 from a float Range gets no boundary: its downward propagation
    // keeps the rotation of q/k in f32 as without this pass (e.g. torch.arange(dtype=float) * inv_freq), which a
    // boundary would stop.
    const auto reach = float_range_reach(model);
    for (const auto& node : kept_nodes) {
        if (!reach.count(node.get())) {
            is_changed |= insert_boundaries(node, kept);
        }
        is_changed |= insert_stops(node, kept, reach);
    }
    return is_changed;
}

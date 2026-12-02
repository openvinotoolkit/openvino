// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/disable_fp16_comp_rope_angles.hpp"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "itt.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/einsum.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/binary_elementwise_arithmetic.hpp"
#include "openvino/op/util/broadcast_base.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "openvino/op/util/squeeze_base.hpp"
#include "openvino/op/util/unary_elementwise_arithmetic.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v4 = ov::op::v4;
namespace v7 = ov::op::v7;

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

// moves or replicates its first input (the data) without computing on it
bool is_shape_op(const std::shared_ptr<ov::Node>& node) {
    if (ov::is_type<v0::Convert>(node)) {
        return node->get_input_element_type(0) == node->get_output_element_type(0);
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

bool is_float_range(const std::shared_ptr<ov::Node>& node) {
    return ov::is_type_any_of<v0::Range, v4::Range>(node) && node->get_output_element_type(0).is_real();
}

// Collects the producers of the frequencies (and of float positions) when their floating-point inputs all come from
// leaves through Convert, Select, Gather, Concat, shape or elementwise operations, so that they are kept with the chain
// (e.g. Phi-3 LongRoPE selects long or short scaling factors with torch.where). The walk follows the floating-point
// inputs only (not a condition, indices or a target shape), so a Convert of integers ends it. The leaves are not
// returned: Parameters and ReadValues are not converted, and Constants are kept as inputs of a kept node. A float Range
// is returned, and each of its inputs is walked on its own: its scalar start, stop and step stay exact, and an input
// that the walk cannot follow leaves out only its own producers.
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
        if (is_constant(current) || ov::is_type_any_of<v0::Parameter, ov::op::util::ReadValueBase>(node)) {
            continue;
        }
        if (is_float_range(node)) {
            nodes.push_back(node);
            for (const auto& input : node->input_values()) {
                if (input.get_element_type().is_real()) {
                    const auto producers = collect_producers(input);
                    nodes.insert(nodes.end(), producers.begin(), producers.end());
                }
            }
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

}  // namespace

bool ov::pass::DisableFP16CompForRopeAngles::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(DisableFP16CompForRopeAngles);

    std::vector<AngleChain> chains;
    // the Sin and Cos types reading each table root, for the Sin/Cos pair of float positions
    std::unordered_map<ov::Node*, std::unordered_set<const ov::DiscreteTypeInfo*>> root_trigs;
    for (const auto& node : model->get_ordered_ops()) {
        // the bodies of If, Loop and TensorIterator are separate models, which ConvertPrecision converts too
        const auto multi_subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node);
        if (multi_subgraph && multi_subgraph->get_transformations_allowed()) {
            ov::op::util::process_subgraph(*this, node);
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

    // Marks a node with its floating-point Constant inputs (and their decompression Converts): the marks are not
    // propagated, so an unmarked Constant would be converted to f16 (inv_freq rounded by up to 2^-11 is 4 rad off at
    // position 8192). A Constant shared with other consumers gets a Convert to f16 for them from
    // AlignMixedFP32FP16Types.
    std::unordered_set<ov::Node*> kept;
    const auto mark = [&](const std::shared_ptr<ov::Node>& node) {
        if (kept.insert(node.get()).second) {
            ov::disable_conversion(node, element::f32, element::f16);
        }
    };
    const auto keep = [&](const std::shared_ptr<ov::Node>& node) {
        mark(node);
        for (const auto& input : node->input_values()) {
            if (input.get_element_type().is_real() && is_constant(input)) {
                const auto constant = input.get_node_shared_ptr();
                mark(constant);
                if (ov::is_type<v0::Convert>(constant)) {
                    mark(constant->get_input_node_shared_ptr(0));
                }
            }
        }
    };
    for (const auto& chain : chains) {
        std::for_each(chain.nodes.begin(), chain.nodes.end(), keep);
        std::for_each(chain.producers.begin(), chain.producers.end(), keep);
        keep(chain.trig);
    }
    // only rt_info is changed
    return false;
}

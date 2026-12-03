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

// One angle table to keep in f32: the Sin or Cos, the nodes from the positions to its input, and the frequencies and
// float positions, whose producers are kept too (see collect_producers)
struct AngleChain {
    std::shared_ptr<ov::Node> trig;
    std::vector<std::shared_ptr<ov::Node>> nodes;
    std::vector<ov::Output<ov::Node>> producer_roots;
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

// the end of a producer walk: Parameters and ReadValues are not converted, and Constants are kept as inputs of a kept
// node
bool is_leaf(const ov::Output<ov::Node>& output) {
    return is_constant(output) || ov::is_type_any_of<v0::Parameter, ov::op::util::ReadValueBase>(output.get_node());
}

// Whether the producer walk follows a node up to leaves (see collect_producers), given followed, the followed nodes
// before it in topological order: a leaf, a float Range, or a Convert, Select, Gather, Concat, shape or elementwise
// operation whose floating-point inputs are all followed
bool is_followed(const std::shared_ptr<ov::Node>& node, const std::unordered_set<ov::Node*>& followed) {
    if ((node->get_output_size() == 1 && is_leaf(node->output(0))) || is_float_range(node)) {
        return true;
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
        return false;
    }
    const auto inputs = node->input_values();
    return std::all_of(inputs.begin(), inputs.end(), [&](const ov::Output<ov::Node>& input) {
        return !input.get_element_type().is_real() || followed.count(input.get_node()) != 0;
    });
}

// Collects the producers of the frequencies (and of float positions) when their floating-point inputs all come from
// leaves through Convert, Select, Gather, Concat, shape or elementwise operations, so that they are kept with the chain
// (e.g. Phi-3 LongRoPE selects long or short scaling factors with torch.where). The walk follows the floating-point
// inputs only (not a condition, indices or a target shape), so a Convert of integers ends it. The leaves are not
// returned. A float Range is returned, and only its followed inputs are walked: its scalar start, stop and step stay
// exact, and an input that the walk cannot follow leaves out only its own producers. Returns only the producers not in
// visited, and adds them to it, so that the walks of all chains return each producer once.
// Returns no producer when the output is not followed (see is_followed).
std::vector<std::shared_ptr<ov::Node>> collect_producers(const ov::Output<ov::Node>& output,
                                                         const std::unordered_set<ov::Node*>& followed,
                                                         std::unordered_set<ov::Node*>& visited) {
    if (followed.count(output.get_node()) == 0) {
        return {};
    }
    std::vector<std::shared_ptr<ov::Node>> nodes;
    std::vector<ov::Output<ov::Node>> to_visit{output};
    while (!to_visit.empty()) {
        const auto current = to_visit.back();
        to_visit.pop_back();
        const auto node = current.get_node_shared_ptr();
        if (!visited.insert(node.get()).second || is_leaf(current)) {
            continue;
        }
        nodes.push_back(node);
        const bool float_range = is_float_range(node);
        for (const auto& input : node->input_values()) {
            if (input.get_element_type().is_real() && (!float_range || followed.count(input.get_node()) != 0)) {
                to_visit.push_back(input);
            }
        }
    }
    return nodes;
}

// Whether a node leads to angles (see collect_table), given tables, the nodes before it in topological order that do
bool is_table(const std::shared_ptr<ov::Node>& node, const std::unordered_set<ov::Node*>& tables) {
    if (ov::is_type<v0::Concat>(node)) {
        const auto inputs = node->input_values();
        return std::all_of(inputs.begin(), inputs.end(), [&](const ov::Output<ov::Node>& input) {
            return tables.count(input.get_node()) != 0;
        });
    }
    if (is_shape_op(node)) {
        return tables.count(node->get_input_node_ptr(0)) != 0;
    }
    const auto data_input = constant_op_data_input(node);
    return (data_input && tables.count(node->get_input_node_ptr(*data_input)) != 0) || is_angle_op(node);
}

// Follows the table from the input of the Sin/Cos up to the angle operations (MatMul, Multiply or Einsum) through
// shape operations, Concats whose every input leads to angles, and constant scales and offsets (an Add, Subtract,
// Multiply or Divide with a Constant, e.g. 2 * pi * (coords @ G) in SAM or the LTX-Video offset). A Multiply with a
// Constant is the angle operation itself when its other input does not lead to angles (positions * inv_freq). The
// positions are integer when an input of the angle operation is a Convert of integers to f32 behind shape operations;
// the other input is then the frequencies. Otherwise the positions are float. The inputs other than integer positions
// are the producer roots of the chain. The node must lead to angles (see is_table).
void collect_table(const std::shared_ptr<ov::Node>& node,
                   AngleChain& chain,
                   std::unordered_set<ov::Node*>& visited,
                   const std::unordered_set<ov::Node*>& tables) {
    if (!visited.insert(node.get()).second) {
        return;
    }
    chain.nodes.push_back(node);
    if (ov::is_type<v0::Concat>(node)) {
        for (const auto& input : node->input_values()) {
            collect_table(input.get_node_shared_ptr(), chain, visited, tables);
        }
        return;
    }
    if (is_shape_op(node)) {
        collect_table(node->get_input_node_shared_ptr(0), chain, visited, tables);
        return;
    }
    const auto data_input = constant_op_data_input(node);
    if (data_input && tables.count(node->get_input_node_ptr(*data_input)) != 0) {
        collect_table(node->get_input_node_shared_ptr(*data_input), chain, visited, tables);
        return;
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
            chain.producer_roots.push_back(node->input_value(i));
        }
    }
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
    // the nodes that the producer walk follows (see is_followed) and that lead to angles (see is_table), computed once
    // in topological order
    std::unordered_set<ov::Node*> followed, tables;
    for (const auto& node : model->get_ordered_ops()) {
        // the bodies of If, Loop and TensorIterator are separate models, which ConvertPrecision converts too
        const auto multi_subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node);
        if (multi_subgraph && multi_subgraph->get_transformations_allowed()) {
            ov::op::util::process_subgraph(*this, node);
        }
        if (is_followed(node, followed)) {
            followed.insert(node.get());
        }
        if (is_table(node, tables)) {
            tables.insert(node.get());
        }
        if (!ov::is_type_any_of<v0::Sin, v0::Cos>(node) || node->get_output_element_type(0) != element::f32) {
            continue;
        }
        root_trigs[table_root(node)].insert(&node->get_type_info());
        if (transformation_callback(node)) {
            continue;
        }
        if (tables.count(node->get_input_node_ptr(0)) == 0) {
            continue;
        }
        AngleChain chain{node, {}, {}};
        std::unordered_set<ov::Node*> visited;
        collect_table(node->get_input_node_shared_ptr(0), chain, visited, tables);
        chains.push_back(std::move(chain));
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
    // one producer walk for the whole model: the producers shared by chains (e.g. the frequencies of a Sin and a Cos,
    // or of the layers) are walked once
    std::unordered_set<ov::Node*> producers_visited;
    for (const auto& chain : chains) {
        std::for_each(chain.nodes.begin(), chain.nodes.end(), keep);
        for (const auto& root : chain.producer_roots) {
            const auto producers = collect_producers(root, followed, producers_visited);
            std::for_each(producers.begin(), producers.end(), keep);
        }
        keep(chain.trig);
    }
    // only rt_info is changed
    return false;
}

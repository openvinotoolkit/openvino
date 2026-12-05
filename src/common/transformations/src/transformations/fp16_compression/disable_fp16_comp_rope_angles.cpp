// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/disable_fp16_comp_rope_angles.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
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
#include "openvino/op/util/squeeze_base.hpp"
#include "openvino/op/util/unary_elementwise_arithmetic.hpp"
#include "openvino/op/variadic_split.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v4 = ov::op::v4;
namespace v7 = ov::op::v7;
namespace v8 = ov::op::v8;

namespace {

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

// Whether a node is integer positions: a Convert of integers to f32, or a shape operation of integer positions, given
// integer_positions, the integer positions before it in topological order
bool is_integer_positions(const std::shared_ptr<ov::Node>& node,
                          const std::unordered_set<ov::Node*>& integer_positions) {
    if (is_shape_op(node)) {
        return integer_positions.count(node->get_input_node_ptr(0)) != 0;
    }
    return ov::is_type<v0::Convert>(node) && node->get_input_element_type(0).is_integral_number() &&
           node->get_output_element_type(0) == ov::element::f32;
}

bool is_float_range(const std::shared_ptr<ov::Node>& node) {
    return ov::is_type_any_of<v0::Range, v4::Range>(node) && node->get_output_element_type(0).is_real();
}

// the end of a producer walk: Parameters and ReadValues (model inputs and states) are not marked, their precision is
// left to ConvertPrecision, and Constants are kept as inputs of a kept node
bool is_leaf(const ov::Output<ov::Node>& output) {
    return is_constant(output) || ov::is_type_any_of<v0::Parameter, ov::op::util::ReadValueBase>(output.get_node());
}

// Whether the producer walk follows a node up to leaves (see collect_producers), given followed, the followed nodes
// before it in topological order: a leaf, a float Range, or a Convert, Select, data movement (Gather, Slice,
// StridedSlice, Split, VariadicSplit, Tile, Concat, shape operation) or elementwise operation whose floating-point
// inputs are all followed
bool is_followed(const std::shared_ptr<ov::Node>& node, const std::unordered_set<ov::Node*>& followed) {
    if ((node->get_output_size() == 1 && is_leaf(node->output(0))) || is_float_range(node)) {
        return true;
    }
    if (!is_shape_op(node) && !ov::is_type_any_of<v0::Convert,
                                                  v1::Select,
                                                  ov::op::util::GatherBase,
                                                  v1::StridedSlice,
                                                  v8::Slice,
                                                  v1::Split,
                                                  v1::VariadicSplit,
                                                  v0::Tile,
                                                  v0::Concat,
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
// leaves through Convert, Select, data movement or elementwise operations (see is_followed), so that they are kept with
// the table (e.g. Phi-3 LongRoPE selects long or short scaling factors with torch.where). The walk goes up the followed
// floating-point inputs only (not a condition, indices or a target shape), so a Convert of integers ends it. The
// floating-point inputs of a followed node are all followed (see is_followed), except for a float Range: it is
// returned, its scalar start, stop and step stay exact, and an input that is not followed leaves out only its own
// producers. The leaves are not returned. Returns only the producers not in visited, and adds them to it, so that the
// walks of all roots return each producer once. Returns no producer when the output is not followed.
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
        for (const auto& input : node->input_values()) {
            if (input.get_element_type().is_real() && followed.count(input.get_node()) != 0) {
                to_visit.push_back(input);
            }
        }
    }
    return nodes;
}

// a node that leads to angles (see collect_table)
struct Table {
    // an angle operation, else a Concat, shape operation or constant scale or offset of tables
    bool angle;
    // whether it reaches an angle operation of float positions (no input is integer positions, see
    // is_integer_positions)
    bool float_positions;
    // the table root: the node reached from it through shape operations
    ov::Node* root;
};

// The table of a node, given tables, the tables before it in topological order, or nothing when the node does not
// lead to angles
std::optional<Table> table_of(const std::shared_ptr<ov::Node>& node,
                              const std::unordered_map<ov::Node*, Table>& tables,
                              const std::unordered_set<ov::Node*>& integer_positions) {
    const auto table = [&](ov::Node* input) -> const Table* {
        const auto it = tables.find(input);
        return it == tables.end() ? nullptr : &it->second;
    };
    if (ov::is_type<v0::Concat>(node)) {
        bool float_positions = false;
        for (const auto& input : node->input_values()) {
            const auto input_table = table(input.get_node());
            if (!input_table) {
                return std::nullopt;
            }
            float_positions |= input_table->float_positions;
        }
        return Table{false, float_positions, node.get()};
    }
    if (is_shape_op(node)) {
        const auto data_table = table(node->get_input_node_ptr(0));
        return data_table ? std::optional<Table>(Table{false, data_table->float_positions, data_table->root})
                          : std::nullopt;
    }
    if (const auto data_input = constant_op_data_input(node)) {
        if (const auto data_table = table(node->get_input_node_ptr(*data_input))) {
            return Table{false, data_table->float_positions, node.get()};
        }
    }
    if (!is_angle_op(node)) {
        return std::nullopt;
    }
    const auto inputs = node->input_values();
    const bool float_positions = std::none_of(inputs.begin(), inputs.end(), [&](const ov::Output<ov::Node>& input) {
        return integer_positions.count(input.get_node()) != 0;
    });
    return Table{true, float_positions, node.get()};
}

// Follows the table from the input of the Sin/Cos up to the angle operations (MatMul, Multiply or Einsum) through
// shape operations, Concats whose every input leads to angles, and constant scales and offsets (an Add, Subtract,
// Multiply or Divide with a Constant, e.g. 2 * pi * (coords @ G) in SAM or the LTX-Video offset). A Multiply with a
// Constant is the angle operation itself when its other input does not lead to angles (positions * inv_freq). The
// positions are integer when an input of the angle operation is a Convert of integers to f32 behind shape operations
// (see is_integer_positions); the other input is then the frequencies. Otherwise the positions are float. The inputs
// other than integer positions are the producer roots of the table. The input must lead to angles (see table_of).
// Appends to nodes the table nodes and integer positions not in visited, and adds them to it, so that the walks of all
// tables collect each node once.
void collect_table(const std::shared_ptr<ov::Node>& input,
                   const std::unordered_map<ov::Node*, Table>& tables,
                   const std::unordered_set<ov::Node*>& integer_positions,
                   std::unordered_set<ov::Node*>& visited,
                   std::vector<std::shared_ptr<ov::Node>>& nodes,
                   std::vector<ov::Output<ov::Node>>& producer_roots) {
    std::vector<std::shared_ptr<ov::Node>> to_visit{input};
    while (!to_visit.empty()) {
        const auto node = to_visit.back();
        to_visit.pop_back();
        if (!visited.insert(node.get()).second) {
            continue;
        }
        nodes.push_back(node);
        if (!tables.at(node.get()).angle) {
            // the inputs that are tables: all the inputs of a Concat, the data of a shape operation (the other inputs
            // are integer) or of a constant scale or offset
            for (const auto& table_input : node->input_values()) {
                if (tables.count(table_input.get_node()) != 0) {
                    to_visit.push_back(table_input.get_node_shared_ptr());
                }
            }
            continue;
        }
        const auto inputs = node->input_values();
        const auto positions = std::find_if(inputs.begin(), inputs.end(), [&](const ov::Output<ov::Node>& angle_input) {
            return integer_positions.count(angle_input.get_node()) != 0;
        });
        for (auto it = inputs.begin(); it != inputs.end(); ++it) {
            if (it != positions) {
                producer_roots.push_back(*it);
            }
        }
        if (positions == inputs.end()) {
            continue;
        }
        // the integer positions are a path of shape operations up to the Convert: the path above a visited node is
        // visited too
        for (auto path = positions->get_node_shared_ptr(); visited.insert(path.get()).second;
             path = path->get_input_node_shared_ptr(0)) {
            nodes.push_back(path);
            if (!is_shape_op(path)) {
                break;
            }
        }
    }
}

}  // namespace

bool ov::pass::DisableFP16CompForRopeAngles::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(DisableFP16CompForRopeAngles);

    // the f32 Sin and Cos reading a table and not rejected by the callback, with the table they read
    std::vector<std::pair<std::shared_ptr<ov::Node>, Table>> trigs;
    // for each table root, a mask of the f32 Sin (1) and Cos (2) reading its tables, callback rejections included, for
    // the Sin/Cos pair of float positions
    constexpr uint8_t sin_bit = 1, cos_bit = 2;
    std::unordered_map<ov::Node*, uint8_t> root_trigs;
    // computed once in topological order: the nodes that the producer walk follows (see is_followed), the integer
    // positions (see is_integer_positions), and the nodes that lead to angles (see table_of)
    std::unordered_set<ov::Node*> followed, integer_positions;
    std::unordered_map<ov::Node*, Table> tables;
    for (const auto& node : model->get_ordered_ops()) {
        // the bodies of If, Loop and TensorIterator are separate models, which ConvertPrecision converts too
        const auto multi_subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node);
        if (multi_subgraph && multi_subgraph->get_transformations_allowed()) {
            ov::op::util::process_subgraph(*this, node);
        }
        if (is_followed(node, followed)) {
            followed.insert(node.get());
        }
        if (is_integer_positions(node, integer_positions)) {
            integer_positions.insert(node.get());
        }
        if (const auto table = table_of(node, tables, integer_positions)) {
            tables.emplace(node.get(), *table);
        }
        if (!ov::is_type_any_of<v0::Sin, v0::Cos>(node) || node->get_output_element_type(0) != element::f32) {
            continue;
        }
        const auto table = tables.find(node->get_input_node_ptr(0));
        if (table == tables.end()) {
            continue;
        }
        root_trigs[table->second.root] |= ov::is_type<v0::Sin>(node) ? sin_bit : cos_bit;
        if (transformation_callback(node)) {
            continue;
        }
        trigs.emplace_back(node, table->second);
    }

    // one table walk for all the kept Sin/Cos, after the pair check: a table shared by several Sin/Cos (e.g. of the
    // layers) is walked once, and the visited set holds only nodes of kept Sin/Cos, so a skipped one hides none of them
    std::unordered_set<ov::Node*> visited;
    std::vector<std::shared_ptr<ov::Node>> nodes;
    std::vector<ov::Output<ov::Node>> producer_roots;
    for (const auto& [trig, table] : trigs) {
        // A Sin alone (or a Cos alone) of float values is an activation, e.g. Snake: x + sin(a * x)^2 / a
        if (table.float_positions && root_trigs.at(table.root) != (sin_bit | cos_bit)) {
            continue;
        }
        collect_table(trig->get_input_node_shared_ptr(0), tables, integer_positions, visited, nodes, producer_roots);
        nodes.push_back(trig);
    }

    // Marks a node with its floating-point Constant inputs (and their decompression Converts): the marks are not
    // propagated, so an unmarked Constant would be converted to f16 (inv_freq rounded by up to 2^-12 is 2 rad off at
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
    std::for_each(nodes.begin(), nodes.end(), keep);
    // one producer walk for the whole model: the producers shared by tables (e.g. the frequencies of a Sin and a Cos,
    // or of the layers) are walked once
    std::unordered_set<ov::Node*> producers_visited;
    for (const auto& root : producer_roots) {
        const auto producers = collect_producers(root, followed, producers_visited);
        std::for_each(producers.begin(), producers.end(), keep);
    }
    // only rt_info is changed
    return false;
}

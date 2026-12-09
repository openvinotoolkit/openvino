// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/disable_fp16_comp_rope_angles.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "itt.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/einsum.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/slice_scatter.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/assign_base.hpp"
#include "openvino/op/util/binary_elementwise_arithmetic.hpp"
#include "openvino/op/util/broadcast_base.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/gather_nd_base.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/op/util/precision_sensitive_attribute.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "openvino/op/util/scatter_base.hpp"
#include "openvino/op/util/scatter_elements_update_base.hpp"
#include "openvino/op/util/scatter_nd_base.hpp"
#include "openvino/op/util/squeeze_base.hpp"
#include "openvino/op/util/unary_elementwise_arithmetic.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/op/variadic_split.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v4 = ov::op::v4;
namespace v6 = ov::op::v6;
namespace v7 = ov::op::v7;
namespace v8 = ov::op::v8;
namespace v12 = ov::op::v12;
namespace v15 = ov::op::v15;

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

// selects, moves or replicates its first input (the data) without computing on it: a shape operation, Gather,
// GatherND, GatherElements, Slice, StridedSlice, Split, VariadicSplit or Tile (the other inputs are integer indices,
// bounds, axes or repeats)
bool is_data_movement(const std::shared_ptr<ov::Node>& node) {
    return is_shape_op(node) || ov::is_type_any_of<ov::op::util::GatherBase,
                                                   ov::op::util::GatherNDBase,
                                                   v6::GatherElements,
                                                   v8::Slice,
                                                   v1::StridedSlice,
                                                   v1::Split,
                                                   v1::VariadicSplit,
                                                   v0::Tile>(node);
}

// merges its floating-point inputs without computing on them: a Concat, or a scatter of updates into the data
// (ScatterUpdate, ScatterNDUpdate, ScatterElementsUpdate, SliceScatter) without a reduction (a reduction computes on
// the values)
bool is_data_merge(const std::shared_ptr<ov::Node>& node) {
    // the reduction forms first: they derive from the scatter bases below
    if (const auto scatter = ov::as_type_ptr<v15::ScatterNDUpdate>(node)) {
        return scatter->get_reduction() == v15::ScatterNDUpdate::Reduction::NONE;
    }
    if (const auto scatter = ov::as_type_ptr<v12::ScatterElementsUpdate>(node)) {
        return scatter->get_reduction() == v12::ScatterElementsUpdate::Reduction::NONE;
    }
    return ov::is_type_any_of<v0::Concat,
                              ov::op::util::ScatterBase,
                              ov::op::util::ScatterNDBase,
                              ov::op::util::ScatterElementsUpdateBase,
                              v15::SliceScatter>(node);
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

// the end of a producer walk: Parameters (model inputs) are not marked, their precision is left to ConvertPrecision,
// and Constants are kept as inputs of a kept node
bool is_leaf(const ov::Output<ov::Node>& output) {
    return is_constant(output) || ov::is_type<v0::Parameter>(output.get_node());
}

// Whether the producer walk follows a node up to leaves (see collect_producers), given followed, the followed nodes
// before it in topological order: a leaf, a float Range, a ReadValue, or a Convert, Select, data movement, merge or
// elementwise operation whose floating-point inputs are all followed. A ReadValue is followed whatever its initializer,
// as a float Range is: the state it reads is kept in f32 (see DisableFP16CompForRopeAngles::run), and the walk goes up
// its initializer only when that is followed.
bool is_followed(const std::shared_ptr<ov::Node>& node, const std::unordered_set<ov::Node*>& followed) {
    if ((node->get_output_size() == 1 && is_leaf(node->output(0))) || is_float_range(node) ||
        ov::is_type<ov::op::util::ReadValueBase>(node)) {
        return true;
    }
    if (!is_data_movement(node) && !is_data_merge(node) &&
        !ov::is_type_any_of<v0::Convert,
                            v1::Select,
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
// leaves through Convert, Select, data movement, merges or elementwise operations (see is_followed), so that they are
// kept with the table (e.g. Phi-3 LongRoPE selects long or short scaling factors with torch.where). The walk goes up
// the followed floating-point inputs only (not a condition, indices or a target shape), so a Convert of integers ends
// it. The floating-point inputs of a followed node are all followed (see is_followed), except for a float Range and a
// ReadValue: they are returned whatever their inputs, and an input that is not followed is left to ConvertPrecision
// with its producers (the Constant inputs are kept with the node, see DisableFP16CompForRopeAngles::run). The leaves
// are not returned. Returns only the producers not in visited, and adds them to it, so that the walks of all roots
// return each producer once. Returns no producer when the output is not followed.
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
    // an angle operation, else a data movement, merge, or constant scale or offset of tables, or a Parameter of angles
    bool angle;
    // whether it reaches an angle operation of float positions (no input is integer positions, see
    // is_integer_positions) or a Parameter of angles
    bool float_positions;
    // the table root: the node reached from it through data movement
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
    // angles given as a model input, e.g. rotary_pos_emb of the Qwen2-VL vision towers exported by optimum-intel: float
    // values, so only a Sin and Cos pair reads them as angles (see DisableFP16CompForRopeAngles::run)
    if (ov::is_type<v0::Parameter>(node)) {
        if (node->get_output_element_type(0) != ov::element::f32) {
            return std::nullopt;
        }
        return Table{false, true, node.get()};
    }
    if (is_data_merge(node)) {
        if (!node->get_output_element_type(0).is_real()) {
            return std::nullopt;
        }
        bool float_positions = false;
        for (const auto& input : node->input_values()) {
            // the indices of a scatter
            if (!input.get_element_type().is_real()) {
                continue;
            }
            const auto input_table = table(input.get_node());
            if (!input_table) {
                return std::nullopt;
            }
            float_positions |= input_table->float_positions;
        }
        return Table{false, float_positions, node.get()};
    }
    if (is_data_movement(node)) {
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

// Follows the table from the input of the Sin/Cos up to the angle operations (MatMul, Multiply or Einsum) through data
// movement, merges whose every floating-point input leads to angles (Concat, scatters), and constant scales and offsets
// (an Add, Subtract, Multiply or Divide with a Constant, e.g. 2 * pi * (coords @ G) in SAM or the LTX-Video offset). A
// Multiply with a Constant is the angle operation itself when its other input does not lead to angles (positions *
// inv_freq). The positions are integer when an input of the angle operation is a Convert of integers to f32 behind
// shape operations (see is_integer_positions); the other input is then the frequencies. Otherwise the positions are
// float. The inputs other than integer positions are the producer roots of the table. A Parameter of angles ends the
// walk and is not collected (the Parameter check below). The input must lead to angles (see table_of). Appends to nodes
// the table nodes and integer positions not in visited, and adds them to it, so that the walks of all tables collect
// each node once.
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
        if (!visited.insert(node.get()).second || ov::is_type<v0::Parameter>(node)) {
            continue;
        }
        nodes.push_back(node);
        if (!tables.at(node.get()).angle) {
            // the inputs that are tables: the floating-point inputs of a merge, the data of a data movement (the other
            // inputs are integer) or of a constant scale or offset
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

// Whether a consumer input of a node kept in f32 gets a Convert to f16 from AlignMixedFP32FP16Types: a floating-point
// input, not precision sensitive, of a node neither kept by this pass (marked last) nor already kept in f32 (by either
// form of disable_conversion). This restates the condition of insert_converts_after_if_needed in
// align_mixed_fp32_fp16_types.cpp: keep the two in sync. Its is_inserted_convert skip needs no check here: a Convert it
// inserts after a kept node is unmarked and becomes a Convert to f16 in the same ConvertPrecision (no longer the same
// type), and one before a kept node is itself kept in f32. MarkSugraphsToKeepInMixedPrecision
// (keep_precision_sensitive_in_fp32) runs after this pass and may still keep in f32 a consumer already rewired to a
// copy: it then reads the copy as it would read the node without the pass, and the copy is computed for nothing.
bool is_converted_to_f16(const ov::Input<ov::Node>& input, const std::unordered_set<ov::Node*>& kept) {
    const auto consumer = input.get_node()->shared_from_this();
    return kept.count(consumer.get()) == 0 && input.get_element_type().is_real() &&
           !ov::is_precision_sensitive(input) &&
           !ov::is_conversion_disabled(consumer, ov::element::f32, ov::element::f16);
}

// Whether a consumer input reads only the shape of its source: the input of a ShapeOf, or the data of a data movement
// not kept whose consumers all read only its shape (the shape of moved data depends on the shape of the data and on
// the other, integer inputs, not on the data values), given shape_only, the data movements already checked. Walks
// on a stack, not a recursion as deep as the chain of data movements.
bool reads_shape_only(const ov::Input<ov::Node>& input,
                      const std::unordered_set<ov::Node*>& kept,
                      std::unordered_map<ov::Node*, bool>& shape_only) {
    // the value of a consumer input known without a walk, or nothing for a data movement not checked yet
    const auto known = [&](const ov::Input<ov::Node>& target) -> std::optional<bool> {
        const auto consumer = target.get_node()->shared_from_this();
        if (ov::is_type_any_of<v0::ShapeOf, v3::ShapeOf>(consumer)) {
            return true;
        }
        if (target.get_index() != 0 || kept.count(consumer.get()) != 0 || !is_data_movement(consumer)) {
            return false;
        }
        const auto it = shape_only.find(consumer.get());
        return it == shape_only.end() ? std::nullopt : std::optional<bool>(it->second);
    };
    if (const auto result = known(input)) {
        return *result;
    }
    // A data movement to check, with its consumer inputs and the next one to read: they are read in order, a data
    // movement not checked yet is checked first, and the first false one ends the check, as in a recursion.
    struct Check {
        ov::Node* node;
        std::vector<ov::Input<ov::Node>> targets;
        size_t next;
    };
    std::vector<Check> to_check;
    const auto push = [&](ov::Node* node) {
        Check check{node, {}, 0};
        for (const auto& output : node->outputs()) {
            for (const auto& target : output.get_target_inputs()) {
                check.targets.push_back(target);
            }
        }
        to_check.push_back(std::move(check));
    };
    push(input.get_node());
    while (!to_check.empty()) {
        auto& check = to_check.back();
        std::optional<bool> value = true;
        for (; check.next < check.targets.size(); ++check.next) {
            value = known(check.targets[check.next]);
            if (!value || !*value) {
                break;
            }
        }
        if (!value) {
            push(check.targets[check.next].get_node());
            continue;
        }
        shape_only.emplace(check.node, *value);
        to_check.pop_back();
    }
    return shape_only.at(input.get_node());
}

// What the other consumers of the kept nodes read (see run): the copies of the copied kept nodes, and the Clamps of
// the kept ReadValues, each made once per node. The copy of a node reads the copies of its copied inputs, the Clamp of
// its kept ReadValue inputs and the original of the others (the nodes that are not kept, and the kept Sin/Cos and
// Assigns), whatever order the nodes are copied in. Made before the marking, so that a copy gets the rt_info of the
// original as it was before the pass. The copy is the node of the model without the pass, so it takes the friendly
// name of the original (the name of the output Convert under names_compatibility_mode, and the name in the execution
// graph), and the original takes the suffix "_f32".
class CopiesAndClamps {
public:
    CopiesAndClamps(const std::unordered_set<ov::Node*>& kept, const std::unordered_set<ov::Node*>& not_copied)
        : m_kept(kept),
          m_not_copied(not_copied) {}

    bool is_copied(ov::Node* node) const {
        return m_kept.count(node) != 0 && m_not_copied.count(node) == 0;
    }

    // The Clamp of a kept ReadValue to the f16 range, marked so that it is kept in f32 (see run)
    std::shared_ptr<v0::Clamp> clamp_of(const std::shared_ptr<ov::Node>& read_value) {
        auto& clamp = m_clamps[read_value.get()];
        if (!clamp) {
            clamp = std::make_shared<v0::Clamp>(read_value->output(0),
                                                static_cast<double>(std::numeric_limits<ov::float16>::lowest()),
                                                static_cast<double>(std::numeric_limits<ov::float16>::max()));
            clamp->set_friendly_name(read_value->get_friendly_name() + "_clamped_to_f16");
            ov::copy_runtime_info(read_value, clamp);
            ov::disable_conversion(clamp, ov::element::f32, ov::element::f16);
        }
        return clamp;
    }

    // Walks on a stack, not a recursion as deep as the kept chain: a node is copied once the copies of its copied
    // inputs exist, in the order of a recursion over the inputs.
    std::shared_ptr<ov::Node> copy_of(const std::shared_ptr<ov::Node>& node) {
        std::vector<std::shared_ptr<ov::Node>> to_copy{node};
        while (!to_copy.empty()) {
            const auto current = to_copy.back();
            if (m_copies.count(current.get()) != 0) {
                to_copy.pop_back();
                continue;
            }
            auto inputs = current->input_values();
            const auto size = to_copy.size();
            for (auto input = inputs.rbegin(); input != inputs.rend(); ++input) {
                if (is_copied(input->get_node()) && m_copies.count(input->get_node()) == 0) {
                    to_copy.push_back(input->get_node_shared_ptr());
                }
            }
            if (to_copy.size() != size) {
                continue;
            }
            to_copy.pop_back();
            for (auto& input : inputs) {
                const auto source = input.get_node_shared_ptr();
                if (is_copied(source.get())) {
                    input = m_copies.at(source.get())->output(input.get_index());
                } else if (m_kept.count(source.get()) != 0 && ov::is_type<ov::op::util::ReadValueBase>(source)) {
                    input = clamp_of(source)->output(0);
                }
            }
            // a Constant copy shares the data of the original (Constant copy constructor)
            auto copy = current->clone_with_new_inputs(inputs);
            // the whole rt_info, not copy_runtime_info: the attributes that are not copyable (decompression,
            // keep_const_precision, disabled constant folding, ...) make the copy behave as the original without the
            // pass
            copy->get_rt_info() = current->get_rt_info();
            for (size_t i = 0; i < current->get_input_size(); ++i) {
                copy->input(i).get_rt_info() = current->input(i).get_rt_info();
            }
            for (size_t i = 0; i < current->get_output_size(); ++i) {
                copy->output(i).get_rt_info() = current->output(i).get_rt_info();
            }
            copy->set_friendly_name(current->get_friendly_name());
            current->set_friendly_name(current->get_friendly_name() + "_f32");
            m_copies.emplace(current.get(), copy);
        }
        return m_copies.at(node.get());
    }

private:
    const std::unordered_set<ov::Node*>& m_kept;
    const std::unordered_set<ov::Node*>& m_not_copied;
    std::unordered_map<ov::Node*, std::shared_ptr<ov::Node>> m_copies;
    std::unordered_map<ov::Node*, std::shared_ptr<v0::Clamp>> m_clamps;
};

}  // namespace

bool ov::pass::DisableFP16CompForRopeAngles::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(DisableFP16CompForRopeAngles);
    return run(model, false);
}

bool ov::pass::DisableFP16CompForRopeAngles::run(const std::shared_ptr<ov::Model>& model, bool in_body) {
    bool changed = false;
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
    // the ReadValues and the Assigns of each variable: they read and write the same state
    struct VariableNodes {
        std::vector<std::shared_ptr<ov::Node>> read_values, assigns;
    };
    std::unordered_map<const ov::op::util::Variable*, VariableNodes> variables;
    for (const auto& node : model->get_ordered_ops()) {
        // the bodies of If, Loop and TensorIterator are separate models, which ConvertPrecision converts too, with
        // convert_input_output_precision (see the readers of a ReadValue below)
        const auto multi_subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node);
        if (multi_subgraph && multi_subgraph->get_transformations_allowed()) {
            for (const auto& body : multi_subgraph->get_functions()) {
                if (body) {
                    changed = run(body, true) || changed;
                }
            }
        }
        if (const auto read_value = ov::as_type_ptr<ov::op::util::ReadValueBase>(node)) {
            variables[read_value->get_variable().get()].read_values.push_back(node);
        } else if (const auto assign = ov::as_type_ptr<ov::op::util::AssignBase>(node)) {
            variables[assign->get_variable().get()].assigns.push_back(node);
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
    // the kept Sin and Cos: the f32 -> f16 boundary of the angles (values in [-1, 1]), not copied
    std::unordered_set<ov::Node*> not_copied;
    for (const auto& [trig, table] : trigs) {
        // A Sin alone (or a Cos alone) of float values is an activation, e.g. Snake: x + sin(a * x)^2 / a
        if (table.float_positions && root_trigs.at(table.root) != (sin_bit | cos_bit)) {
            continue;
        }
        collect_table(trig->get_input_node_shared_ptr(0), tables, integer_positions, visited, nodes, producer_roots);
        nodes.push_back(trig);
        not_copied.insert(trig.get());
    }

    // The kept nodes, collected first and marked last. A node is kept with its floating-point Constant inputs (and
    // their decompression Converts): the marks are not propagated, so an unmarked Constant would be converted to f16
    // (inv_freq rounded by up to 2^-12 is 2 rad off at position 8192). A Constant shared with other consumers stays
    // theirs through a copy (see below).
    std::vector<std::shared_ptr<ov::Node>> kept_nodes;
    std::unordered_set<ov::Node*> kept;
    const auto add = [&](const std::shared_ptr<ov::Node>& node) {
        if (kept.insert(node.get()).second) {
            kept_nodes.push_back(node);
        }
    };
    const auto keep = [&](const std::shared_ptr<ov::Node>& node) {
        add(node);
        for (const auto& input : node->input_values()) {
            if (input.get_element_type().is_real() && is_constant(input)) {
                const auto constant = input.get_node_shared_ptr();
                add(constant);
                if (ov::is_type<v0::Convert>(constant)) {
                    add(constant->get_input_node_shared_ptr(0));
                }
            }
        }
    };
    std::for_each(nodes.begin(), nodes.end(), keep);
    // one producer walk for the whole model: the producers shared by tables (e.g. the frequencies of a Sin and a Cos,
    // or of the layers) are walked once
    std::unordered_set<ov::Node*> producers_visited;
    // the variables whose state is kept in f32
    std::unordered_set<const ov::op::util::Variable*> kept_variables;
    while (!producer_roots.empty()) {
        const auto root = producer_roots.back();
        producer_roots.pop_back();
        for (const auto& producer : collect_producers(root, followed, producers_visited)) {
            keep(producer);
            // The state is produced by the initializers (walked as the inputs of the ReadValues) at the first inference
            // and by the Assigns of its variable at the next ones: every ReadValue and Assign of the variable is kept
            // with the producers of its input, so that the state stays f32 from end to end (a state written in f16 is
            // rounded at each inference) and ConvertPrecision keeps the type of the variable for all of them (it
            // checks the mark of each ReadValue and Assign, see convert_precision.cpp)
            const auto read_value = ov::as_type_ptr<ov::op::util::ReadValueBase>(producer);
            if (!read_value || !kept_variables.insert(read_value->get_variable().get()).second) {
                continue;
            }
            const auto& variable = variables.at(read_value->get_variable().get());
            for (const auto& other : variable.read_values) {
                // collect_producers returns a ReadValue whatever its initializer (see is_followed)
                producer_roots.push_back(other->output(0));
            }
            for (const auto& assign : variable.assigns) {
                keep(assign);
                producer_roots.push_back(assign->input_value(0));
            }
        }
    }

    // The other consumers of the kept nodes, which AlignMixedFP32FP16Types would read through a Convert to f16 (see
    // is_converted_to_f16), get what they get without this pass: a run-time Convert to f16 gives inf from 65520
    // (0 * 1e5 is then NaN), where ConvertPrecision clamps a Constant to the f16 range and saturates a Convert of
    // integers. Not under marks_only: no ConvertPrecision to f16 and no AlignMixedFP32FP16Types follow.
    if (!m_marks_only) {
        for (const auto& node : kept_nodes) {
            // Not copied: a ReadValue, as a copy would be a second reader of the variable kept in f32 (its other
            // consumers read its Clamp), and an Assign, as a copy would be a second writer of the variable. A node
            // already kept in f32 before this pass is copied as the others: this pass keeps its inputs in f32, which
            // can change its value, and the copy keeps its mark and reads the copies of its inputs, as the node without
            // the pass.
            if (ov::is_type_any_of<ov::op::util::ReadValueBase, ov::op::util::AssignBase>(node)) {
                not_copied.insert(node.get());
            }
        }
        // The other value consumers of a kept ReadValue, and the copies that read it, read its Clamp: without this pass
        // they read a state that ConvertPrecision wrote in the f16 range, from a Constant initializer that it clamps
        // (1e5 is 65504, so 0 * state is 0) or from Assigns computed in f16 (a Parameter initializer or a state set by
        // the user is not clamped). With the state kept in f32, a Convert to f16 gives inf from 65520 instead (0 *
        // state is NaN). The Clamp to the f16 range, then the Convert to f16 of AlignMixedFP32FP16Types, give bit for
        // bit, NaN included, the clamped conversion of ConvertPrecision (convert_from_f32_to_f16_with_clamp). The Clamp
        // is kept in f32 so that it clamps the f32 state itself, whatever a run-time Convert to f16 gives out of the
        // range. A copy of a node already kept in f32 reads the Clamp without a Convert: the f32 state in the f16
        // range, not rounded to f16. One Clamp per ReadValue, for all its readers. At the model level, the
        // ConvertPrecision that follows (without convert_input_output_precision and
        // store_original_precision_as_rt_attribute, see the header) keeps the variable in f32 and gives a Result or a
        // Convert the f32 state itself without this pass (wrap_into_original_type skips them): such a consumer is kept
        // in f32 instead of the Clamp, so that it reads the state without a Convert. Not a copy: a kept Convert
        // converts to a float type, which ConvertPrecision turns into f16, so its copy reads the Clamp. In a body
        // (convert_input_output_precision), without this pass the variable and the Results are f16, so a Result or a
        // Convert reads the f16 state as the other consumers: it reads the Clamp.
        CopiesAndClamps views(kept, not_copied);
        std::unordered_map<ov::Node*, bool> shape_only;
        std::vector<ov::Node*> shape_readers;
        for (const auto& node : kept_nodes) {
            for (const auto& output : node->outputs()) {
                bool rewired = false;
                // a copy of the set: safe to rewire. A copy reads the copies of its copied inputs and the Clamps of
                // its ReadValue inputs (copy_of), not a kept node met here, whatever the order of kept_nodes.
                for (auto consumer : output.get_target_inputs()) {
                    if (!is_converted_to_f16(consumer, kept)) {
                        continue;
                    }
                    if (reads_shape_only(consumer, kept, shape_only)) {
                        // reads the original (no copy of a table for a shape), kept in f32 below so that it reads it
                        // without a Convert
                        shape_readers.push_back(consumer.get_node());
                    } else if (views.is_copied(node.get())) {
                        consumer.replace_source_output(views.copy_of(node)->output(output.get_index()));
                        rewired = true;
                    } else if (ov::is_type<ov::op::util::ReadValueBase>(node)) {
                        const auto reader = consumer.get_node()->shared_from_this();
                        if (!in_body && ov::is_type_any_of<v0::Result, v0::Convert>(reader)) {
                            ov::disable_conversion(reader, element::f32, element::f16);
                        } else {
                            consumer.replace_source_output(views.clamp_of(node));
                            changed = true;
                        }
                    }
                }
                if (rewired) {
                    // the copy is the tensor that the other consumers, a Result included, read as without the pass: it
                    // takes the tensor names
                    const auto copy = views.copy_of(node)->output(output.get_index());
                    copy.get_tensor().set_names(output.get_names());
                    output.get_tensor().set_names({});
                    changed = true;
                }
            }
        }
        // the ShapeOfs and the data movements up to them (see reads_shape_only): their values are not read, so f32
        // costs nothing, and AlignMixedFP32FP16Types inserts no Convert of the kept values for them
        std::unordered_set<ov::Node*> shape_marked;
        while (!shape_readers.empty()) {
            const auto reader = shape_readers.back();
            shape_readers.pop_back();
            if (!shape_marked.insert(reader).second) {
                continue;
            }
            ov::disable_conversion(reader->shared_from_this(), element::f32, element::f16);
            if (ov::is_type_any_of<v0::ShapeOf, v3::ShapeOf>(reader)) {
                continue;
            }
            for (const auto& output : reader->outputs()) {
                for (const auto& target : output.get_target_inputs()) {
                    shape_readers.push_back(target.get_node());
                }
            }
        }
    }

    for (const auto& node : kept_nodes) {
        ov::disable_conversion(node, element::f32, element::f16);
    }
    // a change when a consumer reads a copy or a Clamp (here or in a body): the marks change rt_info only
    return changed;
}

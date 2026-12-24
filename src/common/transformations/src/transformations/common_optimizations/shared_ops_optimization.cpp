// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/shared_ops_optimization.hpp"

#include <typeinfo>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/util/sub_graph_base.hpp"
#include "transformations/rt_info/fused_names_attribute.hpp"
#include "transformations/utils/utils.hpp"

using namespace std;
using namespace ov;

namespace v0 = ov::op::v0;
namespace op_util = ov::op::util;
namespace {
bool inputs_from_same_source_or_equal_constants(const std::shared_ptr<Node>& lhs, const std::shared_ptr<Node>& rhs) {
    size_t input_size = lhs->get_input_size();
    if (input_size != rhs->get_input_size())
        return false;
    for (size_t i = 0; i < input_size; ++i) {
        if (op_util::input_sources_are_equal(lhs, rhs, i))
            continue;
        if (!op_util::constants_are_equal(ov::as_type_ptr<v0::Constant>(lhs->get_input_node_shared_ptr(i)),
                                          ov::as_type_ptr<v0::Constant>(rhs->get_input_node_shared_ptr(i))))
            return false;
    }
    return true;
}

void collect_node_attrs(const std::shared_ptr<Node>& node,
                        std::unordered_map<std::shared_ptr<ov::Node>, ov::AnyMap>& node_attributes_cache) {
    if (node_attributes_cache.count(node))
        return;
    node_attributes_cache[node] = op_util::get_comparable_attributes(node);
}

bool nodes_are_equal(const std::shared_ptr<Node>& lhs,
                     const std::shared_ptr<Node>& rhs,
                     std::unordered_map<std::shared_ptr<ov::Node>, ov::AnyMap>& node_attributes_cache) {
    // making sure that nodes are of the same type
    if (lhs->get_type_info() != rhs->get_type_info())
        return false;
    // skipping nodes with control dependencies since replacement may create a loop, and it is hard to detect
    // beforehand. currently control dependencies are used to order execution of Assign-ReadValue pairs. shared op
    // optimization is not relevant for them since one variable is connected to exactly one pair of Assign-ReadValue
    if (!lhs->get_control_dependents().empty() || !lhs->get_control_dependencies().empty())
        return false;
    if (!rhs->get_control_dependents().empty() || !rhs->get_control_dependencies().empty())
        return false;
    // skip comparing rt_info. example: fused_name may have different strings
    // compare inputs: should be same Output<Node> or equal constants
    if (!inputs_from_same_source_or_equal_constants(lhs, rhs))
        return false;
    // compare attributes
    try {
        collect_node_attrs(lhs, node_attributes_cache);
        collect_node_attrs(rhs, node_attributes_cache);
        OPENVINO_ASSERT(node_attributes_cache.count(lhs) && node_attributes_cache.count(rhs));
        if (node_attributes_cache[lhs] != node_attributes_cache[rhs])
            return false;
    } catch (...) {
        // we avoid errors during comparison of objects without equality operands
        // assuming they are not equal
        return false;
    }
    return true;
}

bool shared_node_optimization(const shared_ptr<Model>& model) {
    bool rewritten = false;
    std::unordered_map<std::shared_ptr<ov::Node>, size_t> index_map;
    const auto& order = model->get_ordered_ops();
    for (size_t i = 0; i < order.size(); ++i)
        index_map[order[i]] = i;
    std::unordered_map<std::shared_ptr<ov::Node>, ov::AnyMap> node_attributes_cache;
    for (const auto& op : order) {
        // Recursively apply transformation for sub-graph based operations
        if (auto multi_subgraph_op = ov::as_type_ptr<op_util::MultiSubGraphOp>(op)) {
            for (const auto& sub_graph : multi_subgraph_op->get_functions()) {
                if (sub_graph)
                    rewritten = shared_node_optimization(sub_graph) || rewritten;
            }
        }
        for (const auto& output : op->outputs()) {
            const auto& target_inputs = output.get_target_inputs();
            if (target_inputs.size() <= 1)
                continue;  // nothing to optimize
            unordered_map<Node::type_info_t, vector<std::shared_ptr<Node>>> type_to_node;
            for (const auto& input : target_inputs)
                if (auto node = input.get_node()->shared_from_this())
                    type_to_node[node->get_type_info()].push_back(node);
            for (auto& item : type_to_node) {
                auto& shared_nodes = item.second;
                if (shared_nodes.size() < 2)
                    continue;
                // sort shared_nodes so that root would be the earliest in the topological order
                // it is critical for continuous application of this optimization
                std::sort(shared_nodes.begin(),
                          shared_nodes.end(),
                          [&index_map](const std::shared_ptr<ov::Node>& a, const std::shared_ptr<ov::Node>& b) {
                              return index_map[a] < index_map[b];
                          });

                std::vector<bool> visited_nodes(shared_nodes.size(), false);
                for (size_t i = 0; i < visited_nodes.size(); ++i) {
                    if (visited_nodes[i])
                        continue;
                    const auto& root_op = shared_nodes[i];
                    visited_nodes[i] = true;
                    for (size_t j = i + 1; j < visited_nodes.size(); ++j) {
                        if (visited_nodes[j])
                            continue;
                        const auto& child_op = shared_nodes[j];

                        // no functionality is implemented to compare bodies of MultiSubGraphOp operations
                        if (ov::as_type_ptr<op_util::MultiSubGraphOp>(root_op)) {
                            continue;
                        }

                        if (nodes_are_equal(root_op, child_op, node_attributes_cache)) {
                            rewritten =
                                replace_outputs_update_name(child_op->outputs(), root_op->outputs()) || rewritten;
                            visited_nodes[j] = true;
                        }
                    }
                }
            }
        }
    }
    return rewritten;
}

constexpr char topology_dependency_key[] = "topological_sort_op_depends_on";
constexpr char topology_weight_key[] = "topological_sort_weight";

bool can_merge_constant_rt_info(const ov::RTMap& lhs, const ov::RTMap& rhs) {
    static const std::string fused_names_key = ov::FusedNames::get_type_info_static();
    static const std::string weightless_key = ov::WeightlessCacheAttribute::get_type_info_static();
    // Replacement merges FusedNames and invalidates the derived symbolic-sort
    // metadata. Other unknown metadata may affect how a consumer uses the Constant.
    const auto only_known_attributes = [&](const ov::RTMap& rt_info) {
        return std::all_of(rt_info.begin(), rt_info.end(), [&](const ov::RTMap::value_type& item) {
            return (item.first == fused_names_key && item.second.is<ov::FusedNames>()) ||
                   (item.first == topology_dependency_key && item.second.is<bool>()) ||
                   (item.first == topology_weight_key && item.second.is<int64_t>()) ||
                   (item.first == weightless_key && item.second.is<ov::WeightlessCacheAttribute>());
        });
    };
    if (!only_known_attributes(lhs) || !only_known_attributes(rhs))
        return false;
    const auto lhs_attr = lhs.find(weightless_key);
    const auto rhs_attr = rhs.find(weightless_key);
    if (lhs_attr == lhs.end() || rhs_attr == rhs.end())
        return lhs_attr == lhs.end() && rhs_attr == rhs.end();
    const auto& l = lhs_attr->second.as<ov::WeightlessCacheAttribute>();
    const auto& r = rhs_attr->second.as<ov::WeightlessCacheAttribute>();
    return l.original_size == r.original_size && l.bin_offset == r.bin_offset && l.original_dtype == r.original_dtype;
}

struct ConstantKey {
    const void* data;
    Shape shape;
    Strides strides;

    bool operator==(const ConstantKey& other) const {
        return data == other.data && shape == other.shape && strides == other.strides;
    }
};

struct ConstantKeyHash {
    size_t operator()(const ConstantKey& key) const {
        return std::hash<const void*>()(key.data);
    }
};

// The data pointer, shape and byte strides identify boolean aliases without reading the weights.
bool shared_boolean_constant_optimization(const shared_ptr<Model>& model) {
    bool rewritten = false;
    std::unordered_map<ConstantKey, std::vector<std::shared_ptr<v0::Constant>>, ConstantKeyHash> groups;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto multi_subgraph_op = ov::as_type_ptr<op_util::MultiSubGraphOp>(op)) {
            for (const auto& sub_graph : multi_subgraph_op->get_functions()) {
                if (sub_graph)
                    rewritten = shared_boolean_constant_optimization(sub_graph) || rewritten;
            }
        } else if (auto constant = ov::as_type_ptr<v0::Constant>(op)) {
            const auto output = constant->output(0);
            if (output.get_element_type() != element::boolean || typeid(*constant) != typeid(v0::Constant) ||
                constant->get_byte_size() == 0 || !constant->get_control_dependents().empty() ||
                !constant->get_control_dependencies().empty() || !output.get_rt_info().empty() ||
                !output.get_tensor().get_rt_info().empty())
                continue;
            ConstantKey key{constant->get_data_ptr(), output.get_shape(), constant->get_strides()};
            if (key.data)
                groups[std::move(key)].push_back(std::move(constant));
        }
    }
    for (auto& group : groups) {
        auto& constants = group.second;
        std::vector<bool> merged(constants.size(), false);
        for (size_t i = 0; i < constants.size(); ++i) {
            if (merged[i])
                continue;
            const auto& root = constants[i];
            for (size_t j = i + 1; j < constants.size(); ++j) {
                if (merged[j] || !can_merge_constant_rt_info(root->get_rt_info(), constants[j]->get_rt_info()))
                    continue;
                if (replace_output_update_name(constants[j]->output(0), root->output(0))) {
                    root->get_rt_info().erase(topology_dependency_key);
                    root->get_rt_info().erase(topology_weight_key);
                    merged[j] = true;
                    rewritten = true;
                }
            }
        }
    }
    return rewritten;
}

bool shape_of_upgrade(const shared_ptr<Model>& model) {
    bool rewritten = false;
    for (const auto& op : model->get_ordered_ops()) {
        // Recursively apply transformation for sub-graph based operations
        if (auto multi_subgraph_op = ov::as_type_ptr<op_util::MultiSubGraphOp>(op)) {
            for (const auto& sub_graph : multi_subgraph_op->get_functions()) {
                if (sub_graph)
                    rewritten = shape_of_upgrade(sub_graph) || rewritten;
            }
        } else if (auto v1_shape_of = ov::as_type_ptr<v0::ShapeOf>(op)) {
            // keep the output type: a type-relaxed v0::ShapeOf may already produce i32
            auto v3_shape_of = std::make_shared<ov::op::v3::ShapeOf>(v1_shape_of->input_value(0),
                                                                     v1_shape_of->get_output_element_type(0));
            v3_shape_of->set_friendly_name(v1_shape_of->get_friendly_name());
            ov::replace_output_update_name(v1_shape_of, v3_shape_of);
            rewritten = true;
        }
    }
    return rewritten;
}

}  // namespace
bool pass::SharedOpOptimization::run_on_model(const shared_ptr<Model>& model) {
    RUN_ON_FUNCTION_SCOPE(SharedOpOptimization);

    bool rewritten = shape_of_upgrade(model);
    rewritten = shared_node_optimization(model) || rewritten;
    return rewritten;
}

bool pass::DeduplicateAliasedBooleanConstants::run_on_model(const shared_ptr<Model>& model) {
    RUN_ON_FUNCTION_SCOPE(DeduplicateAliasedBooleanConstants);
    return shared_boolean_constant_optimization(model);
}

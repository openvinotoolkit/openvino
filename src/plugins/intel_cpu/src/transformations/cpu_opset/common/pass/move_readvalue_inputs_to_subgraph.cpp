// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "move_readvalue_inputs_to_subgraph.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <unordered_set>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/cpu_opset/common/op/read_value_with_subgraph.hpp"

ov::intel_cpu::MoveReadValueInputsToSubgraph::MoveReadValueInputsToSubgraph() {
    MATCHER_SCOPE(MoveReadValueInputsToSubgraph);
    using namespace ov::pass::pattern;

    auto readvalue_pattern = pass::pattern::wrap_type<ov::op::v6::ReadValue>();

    ov::matcher_pass_callback callback = [=](Matcher& m) {
        const auto& pattern_map = m.get_pattern_value_map();
        auto readvalue = as_type_ptr<ov::op::v6::ReadValue>(pattern_map.at(readvalue_pattern).get_node_shared_ptr());
        if (!readvalue || readvalue->get_input_size() != 1U) {
            return false;
        }

        if (auto it = readvalue->get_rt_info().find("DisableInitSubgraphFusing");
            it != readvalue->get_rt_info().end() && it->second.as<bool>()) {
            return false;
        }

        NodeVector subgraph_nodes;
        std::unordered_set<std::shared_ptr<ov::Node>> visited_path_to_output;  // Cache nodes which connect to Output.
        std::unordered_set<std::shared_ptr<ov::Node>> visited_path_to_rv;  // Cache nodes which connect to ReadValue.
        OutputVector inputs = {};

        // DFS, Check if current node's final successor is only ReadValue.
        std::function<void(std::shared_ptr<ov::Node>, bool&)> dfs = [&](const std::shared_ptr<ov::Node>& node,
                                                                        bool& found_output) {
            if (found_output) {
                return;
            }

            if (visited_path_to_output.find(node) != visited_path_to_output.end()) {
                found_output = true;
                return;
            }

            if (visited_path_to_rv.find(node) != visited_path_to_rv.end()) {
                return;
            }

            const auto users = node->get_users();

            // node is Output
            if (users.empty()) {
                found_output = true;
                return;
            }

            bool any_child_on_output_path = false;
            for (const auto& son : users) {
                if (son == readvalue) {
                    continue;
                }

                bool new_found_output = false;
                dfs(son, new_found_output);
                if (new_found_output) {
                    any_child_on_output_path = true;
                }
            }

            if (any_child_on_output_path) {
                visited_path_to_output.insert(std::shared_ptr<ov::Node>(node));
                found_output = any_child_on_output_path;
            }
        };

        auto add_input = [&](const ov::Output<ov::Node>& value) {
            if (std::find(inputs.begin(), inputs.end(), value) == inputs.end()) {
                inputs.emplace_back(value);
            }
        };

        std::function<void(const ov::Output<ov::Node>&)> reverse_dfs = [&](const ov::Output<ov::Node>& value) {
            const auto node = value.get_node_shared_ptr();
            if (visited_path_to_output.find(node) != visited_path_to_output.end()) {
                add_input(value);
                return;
            }

            if (visited_path_to_rv.find(node) != visited_path_to_rv.end()) {
                return;
            }

            if (ov::op::util::is_parameter(node)) {
                add_input(value);
                return;
            }

            // Check if the current node has path(bypassing the ReadValue node) to the Output node via dfs algorithm.
            bool found_output = false;  // Flag: find Output node
            dfs(node, found_output);

            if (found_output) {
                add_input(value);
                visited_path_to_output.emplace(std::shared_ptr<ov::Node>(node));
                return;
            }

            visited_path_to_rv.emplace(std::shared_ptr<ov::Node>(node));

            // Cache to subgraph_nodes
            subgraph_nodes.emplace_back(node);

            for (size_t i = 0; i < node->get_input_size(); i++) {
                reverse_dfs(node->input_value(i));
            }
        };

        // Reverse DFS ReadValue, find all suitable nodes and move them to subgraph_nodes.
        reverse_dfs(readvalue->input_value(0));

        if (inputs.empty() || subgraph_nodes.empty()) {
            return false;
        }

        // Subgraph's input
        auto params = ParameterVector{};
        for (const auto& inp : inputs) {
            auto param = std::make_shared<ov::op::v0::Parameter>(inp.get_element_type(), inp.get_partial_shape());
            params.push_back(param);
            for (const auto& child : inp.get_target_inputs()) {
                auto it = std::find(subgraph_nodes.begin(), subgraph_nodes.end(), child.get_node()->shared_from_this());
                if (it != subgraph_nodes.end()) {
                    child.replace_source_output(param);
                }
            }
        }

        // Subgraph's output
        auto last_node = readvalue->input_value(0);
        auto output = std::make_shared<ov::op::v0::Result>(last_node);
        auto func = std::make_shared<Model>(ov::ResultVector({output}), params, "state_init_submodel");

        auto new_rv = std::make_shared<ov::intel_cpu::ReadValueWithSubgraph>(readvalue->get_variable(), func);

        for (size_t i = 0; i < inputs.size(); i++) {
            new_rv->set_input(inputs[i], params[i]);
        }
        new_rv->set_output(output);

        // Replace ReadValue with ov::intel_cpu::ReadValueWithSubgraph
        new_rv->set_friendly_name(readvalue->get_friendly_name());
        ov::replace_node(readvalue, new_rv);
        ov::copy_runtime_info(subgraph_nodes, new_rv);
        new_rv->validate_and_infer_types();
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(readvalue_pattern, matcher_name);
    this->register_matcher(m, callback);
}

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/pass/make_stateless.hpp"

#include <map>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/util/assign_base.hpp"
#include "openvino/op/util/node_util.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "openvino/op/util/variable.hpp"

bool ov::pass::MakeStateless::selected(const std::string& variable_id) const {
    return m_variable_ids.empty() || m_variable_ids.count(variable_id) > 0;
}

namespace {

// Removes the control dependencies that the nodes in `group` have on each other.
// Merging such nodes into a single replacement would otherwise turn those edges into
// a self-dependency of the replacement and break topological validation.
void remove_intra_group_control_dependencies(
        const std::vector<std::shared_ptr<ov::op::util::ReadValueBase>>& group) {
    for (size_t i = 0; i < group.size(); ++i) {
        for (size_t j = 0; j < group.size(); ++j) {
            if (i != j) {
                group[i]->remove_control_dependency(group[j]);
            }
        }
    }
}

}  // namespace

bool ov::pass::MakeStateless::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(MakeStateless);

    // Group readers and writers by variable id. A variable can be read by several ReadValue
    // operations (all of them produce the same state value) and written by at most one Assign
    // operation; anything else cannot be represented without explicit state merge logic.
    // Writers are collected from all operations so that an Assign consumed by a Result
    // without being registered as a sink is not silently missed.
    std::map<std::string, std::vector<std::shared_ptr<ov::op::util::ReadValueBase>>> reads;
    std::map<std::string, std::shared_ptr<ov::op::util::AssignBase>> writes;
    for (const auto& op : model->get_ops()) {
        if (auto read_value = ov::as_type_ptr<ov::op::util::ReadValueBase>(op)) {
            if (selected(read_value->get_variable_id())) {
                reads[read_value->get_variable_id()].push_back(read_value);
            }
        } else if (auto assign = ov::as_type_ptr<ov::op::util::AssignBase>(op)) {
            if (selected(assign->get_variable_id())) {
                OPENVINO_ASSERT(writes.count(assign->get_variable_id()) == 0,
                                "MakeStateless transformation doesn't support several Assign "
                                "operations for the variable '",
                                assign->get_variable_id(),
                                "'.");
                writes[assign->get_variable_id()] = assign;
            }
        }
    }

    ov::ParameterVector new_parameters;
    ov::ResultVector new_results;

    for (const auto& read : reads) {
        const auto& variable_id = read.first;
        const auto& read_values = read.second;

        // All ReadValue operations of one variable represent the same state value: all of them
        // are replaced by a single Parameter named after the variable id.
        const auto& first = read_values.front();
        for (const auto& read_value : read_values) {
            OPENVINO_ASSERT(read_value->get_output_element_type(0) == first->get_output_element_type(0) &&
                                read_value->get_output_partial_shape(0) == first->get_output_partial_shape(0),
                            "MakeStateless transformation doesn't support ReadValue operations of the variable '",
                            variable_id,
                            "' with different types or shapes.");
        }

        // Control dependencies among the readers of one variable would be transferred to the
        // shared Parameter as a self-dependency by replace_node, so they are removed first.
        for (size_t i = 0; i < read_values.size(); ++i) {
            for (size_t j = 0; j < read_values.size(); ++j) {
                if (i != j) {
                    read_values[i]->remove_control_dependency(read_values[j]);
                }
            }
        }

        auto parameter = std::make_shared<ov::op::v0::Parameter>(first->get_output_element_type(0),
                                                                 first->get_output_partial_shape(0));
        ov::op::util::set_name(*parameter, variable_id);
        ov::copy_runtime_info(first, parameter);
        for (const auto& read_value : read_values) {
            ov::replace_node(read_value, parameter);
        }
        // The replaced readers are detached from the graph; clear the control dependencies they
        // still hold so that their destruction cannot leave dangling dependent entries behind.
        for (const auto& read_value : read_values) {
            read_value->clear_control_dependencies();
        }
        new_parameters.push_back(parameter);

        // The state value written by the corresponding Assign is exposed as a Result, keeping
        // the produced data reachable after the sink is removed.
        const auto& write = writes.find(variable_id);
        if (write == writes.end()) {
            continue;
        }
        auto result = std::make_shared<ov::op::v0::Result>(write->second->input_value(0));
        ov::copy_runtime_info(write->second, result);
        // Data consumers of the Assign read the underlying value directly, and its control
        // dependents are transferred to the Result, so that removing the sink cannot leave
        // dangling references to the Assign.
        write->second->output(0).replace(result->input_value(0));
        write->second->transfer_control_dependents(result);
        // The Assign is dropped from the graph; clear the control dependencies it still holds so
        // that its destruction cannot leave dangling dependent entries behind.
        write->second->clear_control_dependencies();
        model->remove_sink(write->second);
        new_results.push_back(result);
    }

    // Variables that are written but never read cannot keep the written data reachable either:
    // their Assign input value is exposed as a Result as well.
    for (const auto& write : writes) {
        if (reads.count(write.first) > 0) {
            continue;
        }
        auto result = std::make_shared<ov::op::v0::Result>(write.second->input_value(0));
        ov::copy_runtime_info(write.second, result);
        write.second->output(0).replace(result->input_value(0));
        write.second->transfer_control_dependents(result);
        write.second->clear_control_dependencies();
        model->remove_sink(write.second);
        new_results.push_back(result);
    }

    // Variables are registered by pointer: two ReadValue operations constructed with the same
    // variable id own distinct Variable objects, so every converted reader/writer contributes
    // its own Variable pointer for removal.
    std::vector<ov::op::util::Variable::Ptr> variables_to_remove;
    std::unordered_set<ov::op::util::Variable*> seen_variables;
    for (const auto& read : reads) {
        for (const auto& read_value : read.second) {
            auto variable = read_value->get_variable();
            if (variable && seen_variables.insert(variable.get()).second) {
                variables_to_remove.push_back(std::move(variable));
            }
        }
    }
    for (const auto& write : writes) {
        if (auto variable = write.second->get_variable()) {
            if (seen_variables.insert(variable.get()).second) {
                variables_to_remove.push_back(std::move(variable));
            }
        }
    }
    for (const auto& variable : variables_to_remove) {
        model->remove_variable(variable);
    }

    model->add_parameters(new_parameters);
    model->add_results(new_results);
    return true;
}

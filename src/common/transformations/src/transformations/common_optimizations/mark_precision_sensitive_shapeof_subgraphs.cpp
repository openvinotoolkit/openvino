// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/mark_precision_sensitive_shapeof_subgraphs.hpp"

#include <deque>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "itt.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/op/util/precision_sensitive_attribute.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/rt_info/is_shape_subgraph.hpp"
#include "transformations/rt_info/nonconvertible_divide.hpp"
#include "transformations/utils/utils.hpp"

using namespace std;

namespace op_util = ov::op::util;

namespace {

using ShapePathVisited = std::unordered_map<ov::Node*, std::unordered_set<size_t>>;

void visit_shape_path_across_subgraphs(const ov::Output<ov::Node>& value,
                                       ShapePathVisited& visited,
                                       const std::function<void(ov::Node*)>& markup_func) {
    auto* node = value.get_node();
    if (!visited[node].insert(value.get_index()).second) {
        return;
    }

    markup_func(node);
    if (ov::is_type<ov::op::v0::ShapeOf>(node) || ov::is_type<ov::op::v3::ShapeOf>(node)) {
        return;
    }

    if (auto sub_graph_node = ov::as_type<op_util::MultiSubGraphOp>(node)) {
        for (size_t body_index = 0; body_index < sub_graph_node->get_internal_subgraphs_size(); ++body_index) {
            const auto body = sub_graph_node->get_function(body_index);
            for (const auto& output_description : sub_graph_node->get_output_descriptions(body_index)) {
                if (output_description->m_output_index == value.get_index()) {
                    const auto body_value_index = output_description->m_body_value_index;
                    const auto body_value = body->get_results().at(body_value_index)->input_value(0);
                    visit_shape_path_across_subgraphs(body_value, visited, markup_func);
                }
            }
        }
    }

    for (const auto& input : node->input_values()) {
        visit_shape_path_across_subgraphs(input, visited, markup_func);
    }
}

}  // namespace

ov::pass::MarkPrecisionSensitiveShapeOfSubgraphs::MarkPrecisionSensitiveShapeOfSubgraphs() {
    m_markup_func = [](Node* node) {
        ov::disable_conversion(node->shared_from_this(), element::f16);
    };
}

ov::pass::MarkPrecisionSensitiveConstants::MarkPrecisionSensitiveConstants() {
    m_markup_func = [](Node* node) {
        if (ov::is_type<ov::op::v0::Constant>(node)) {
            ov::disable_conversion(node->shared_from_this(), element::f16);
        }
    };
}

ov::pass::MarkDividesInShapeSubgraphs::MarkDividesInShapeSubgraphs() {
    m_markup_func = [](Node* node) {
        if (ov::is_type<ov::op::v1::Divide>(node)) {
            ov::disable_divide_conversion(node->shared_from_this());
        }
    };
}

bool ov::pass::MarkPrecisionSensitiveShapeOfSubgraphs::run_on_model(const shared_ptr<ov::Model>& f) {
    RUN_ON_MODEL_SCOPE(MarkPrecisionSensitiveShapeOfSubgraphs);
    deque<Node*> nodes;
    unordered_set<Node*> visited;
    ShapePathVisited shape_path_visited;

    for (const auto& r : f->get_results()) {
        nodes.push_back(r.get());
        visited.insert(r.get());
    }
    for (const auto& r : f->get_sinks()) {
        nodes.emplace_back(r.get());
        visited.insert(r.get());
    }

    while (!nodes.empty()) {
        auto curr_node = nodes.front();
        nodes.pop_front();
        for (const auto& input : curr_node->inputs()) {
            if (ov::is_precision_sensitive(input)) {
                visited.insert(input.get_source_output().get_node());
                visit_shape_path_across_subgraphs(input.get_source_output(), shape_path_visited, m_markup_func);
            }
        }

        for (auto& input_value : curr_node->input_values()) {
            // continue searching
            const auto& input_node = input_value.get_node();
            if (visited.count(input_node))
                continue;

            if (auto sub_graph_node = ov::as_type<op_util::MultiSubGraphOp>(input_node)) {
                size_t sub_graphs_num = sub_graph_node->get_internal_subgraphs_size();
                for (size_t sub_graph_ind = 0; sub_graph_ind < sub_graphs_num; ++sub_graph_ind) {
                    auto sub_graph = sub_graph_node->get_function(static_cast<int>(sub_graph_ind));
                    run_on_model(sub_graph);
                }
            }
            nodes.push_front(input_node);
            visited.insert(input_node);
        }
    }
    return true;
}

ov::pass::MarkShapeOfSubgraphs::MarkShapeOfSubgraphs() {
    m_markup_func = [](Node* node) {
        mark_shape_subgraph(node->shared_from_this());
    };
}

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/if.hpp"

#include <algorithm>

#include "core/graph.hpp"
#include "core/operator_set.hpp"
#include "openvino/core/model.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "translate_session.hpp"
using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx::opset_1 {

namespace detail {
static ov::Output<ov::Node> normalize_if_condition(const ov::Output<ov::Node>& condition) {
    const auto& shape = condition.get_partial_shape();
    if (shape.rank().is_static()) {
        if (shape.rank().get_length() <= 1) {
            return condition;
        }
        FRONT_END_GENERAL_CHECK(std::all_of(shape.begin(),
                                           shape.end(),
                                           [](const ov::Dimension& dim) {
                                               return dim.compatible(ov::Dimension{1});
                                           }),
                                "ONNX If condition must contain exactly one element. Got shape ",
                                shape);
    }

    // Reshaping to a scalar requires exactly one element at runtime.
    const auto scalar_shape = v0::Constant::create(ov::element::i64, ov::Shape{0}, std::vector<int64_t>{});
    return std::make_shared<v1::Reshape>(condition, scalar_shape, false);
}

ov::OutputVector if_legacy(const ov::frontend::onnx::Node& node) {
    const auto& ng_inputs = node.get_ov_inputs();
    FRONT_END_GENERAL_CHECK(ng_inputs.size() == 1, "If operator takes only one input");

    const auto& subgraphs = node.get_subgraphs();
    FRONT_END_GENERAL_CHECK(subgraphs.count("then_branch") == 1, "Missing 'then_branch' attribute");
    auto then_subgraph = subgraphs.at("then_branch");
    const auto& then_params = then_subgraph->get_ng_parameters();
    auto then_branch =
        std::make_shared<ov::Model>(then_subgraph->get_ov_outputs(), then_params, then_subgraph->get_name());
    FRONT_END_GENERAL_CHECK(subgraphs.count("else_branch") == 1, "Missing 'else_branch' attribute");
    auto else_subgraph = subgraphs.at("else_branch");
    const auto& else_params = else_subgraph->get_ng_parameters();
    auto else_branch =
        std::make_shared<ov::Model>(else_subgraph->get_ov_outputs(), else_params, else_subgraph->get_name());

    auto if_node = std::make_shared<v8::If>(normalize_if_condition(ng_inputs.at(0)));
    if_node->set_then_body(then_branch);
    if_node->set_else_body(else_branch);

    const auto then_branch_inputs_from_parent = then_subgraph->get_inputs_from_parent();
    FRONT_END_GENERAL_CHECK(then_branch_inputs_from_parent.size() == then_params.size(),
                            "Number of inputs to 'then_branch' is invalid. Expected " +
                                std::to_string(then_branch_inputs_from_parent.size()) + ", actual " +
                                std::to_string(then_params.size()));
    auto then_param = then_params.cbegin();
    for (const auto& from_parent : then_branch_inputs_from_parent) {
        if_node->set_input(from_parent, *then_param, nullptr);
        then_param++;
    }
    const auto else_branch_inputs_from_parent = else_subgraph->get_inputs_from_parent();
    FRONT_END_GENERAL_CHECK(else_branch_inputs_from_parent.size() == else_params.size(),
                            "Number of inputs to 'else_branch' is invalid. Expected " +
                                std::to_string(else_branch_inputs_from_parent.size()) + ", actual " +
                                std::to_string(else_params.size()));
    auto else_param = else_params.cbegin();
    for (const auto& from_parent : else_branch_inputs_from_parent) {
        if_node->set_input(from_parent, nullptr, *else_param);
        else_param++;
    }
    FRONT_END_GENERAL_CHECK(then_branch->get_results().size() == else_branch->get_results().size(),
                            "'then' and 'else' branches have to have the same number of outputs");
    auto else_result = else_branch->get_results().cbegin();
    for (const auto& then_result : then_branch->get_results()) {
        if_node->set_output(then_result, *else_result);
        else_result++;
    }
    if_node->validate_and_infer_types();

    return if_node->outputs();
}

ov::OutputVector if_op(const ov::frontend::onnx::Node& node) {
    const auto& ng_inputs = node.get_ov_inputs();
    FRONT_END_GENERAL_CHECK(ng_inputs.size() == 1, "If operator takes only one input");

    auto if_node = std::make_shared<v8::If>(normalize_if_condition(ng_inputs[0]));

    auto then_branch = node.get_attribute_value<std::shared_ptr<ov::Model>>("then_branch", nullptr);
    FRONT_END_GENERAL_CHECK(then_branch != nullptr, "Missing 'then_branch' attribute");
    auto else_branch = node.get_attribute_value<std::shared_ptr<ov::Model>>("else_branch", nullptr);
    FRONT_END_GENERAL_CHECK(else_branch != nullptr, "Missing 'else_branch' attribute");

    if_node->set_then_body(then_branch);
    if_node->set_else_body(else_branch);

    auto translate_session = node.get_translate_session();

    const auto& then_params = then_branch->get_parameters();
    const auto& else_params = else_branch->get_parameters();

    for (auto& input : then_params) {
        const auto& names = input->output(0).get_names();
        ov::Output<ov::Node> known_input;
        for (const auto& name : names) {
            known_input = translate_session->lookup_tensor(name);
            if (known_input.get_node() != nullptr) {
                break;
            }
        }
        if (known_input.get_node() != nullptr) {
            if_node->set_input(known_input, input, nullptr);
        } else {
            FRONT_END_THROW("Non-existent connection in then-branch to " + input->get_friendly_name());
        }
    }

    for (auto& input : else_params) {
        const auto& names = input->output(0).get_names();
        ov::Output<ov::Node> known_input;
        for (const auto& name : names) {
            known_input = translate_session->lookup_tensor(name);
            if (known_input.get_node() != nullptr) {
                break;
            }
        }
        if (known_input.get_node() != nullptr) {
            if_node->set_input(known_input, nullptr, input);
        } else {
            FRONT_END_THROW("Non-existent connection in else-branch to " + input->get_friendly_name());
        }
    }

    auto then_results = then_branch->get_results();
    auto else_results = else_branch->get_results();

    // The InputModel for subgraphs may register parent-scope tensors (that are
    // also outputs of the parent graph) as additional subgraph outputs. Trim
    // branches to the ONNX node's declared output count, but only trim results
    // that are parent-scope pass-throughs (Parameter → Result chains), not
    // genuine computation outputs.
    const size_t expected_outputs = node.get_outputs_size();
    auto trim_parent_scope_results = [](ov::ResultVector& branch_results, size_t target) {
        while (branch_results.size() > target) {
            auto last = branch_results.back();
            auto src = last->input_value(0).get_node_shared_ptr();
            // Accept: Parameter, Constant, or single-input node wrapping Parameter/Constant
            bool is_passthrough = ov::is_type<v0::Parameter>(src) || ov::is_type<v0::Constant>(src);
            if (!is_passthrough && src->get_input_size() == 1 && src->get_output_size() == 1) {
                auto inner = src->input_value(0).get_node_shared_ptr();
                is_passthrough = ov::is_type<v0::Parameter>(inner) || ov::is_type<v0::Constant>(inner);
            }
            if (!is_passthrough)
                break;
            branch_results.pop_back();
        }
    };
    trim_parent_scope_results(then_results, expected_outputs);
    trim_parent_scope_results(else_results, expected_outputs);

    FRONT_END_GENERAL_CHECK(then_results.size() == else_results.size(),
                            "'then' and 'else' branches have to have the same number of outputs");
    int output_size = static_cast<int>(then_results.size());
    for (int ind = 0; ind < output_size; ++ind) {
        if_node->set_output(then_results[ind], else_results[ind]);
    }

    if_node->validate_and_infer_types();
    return if_node->outputs();
}
}  // namespace detail

ov::OutputVector if_op(const ov::frontend::onnx::Node& node) {
    if (!node.has_decoder()) {
        return detail::if_legacy(node);
    } else {
        return detail::if_op(node);
    }
}
ONNX_OP("If", OPSET_SINCE(1), ai_onnx::opset_1::if_op);
}  // namespace ov::frontend::onnx::ai_onnx::opset_1

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/loop.hpp"

#include <unordered_set>
#include <utility>

#include "core/null_node.hpp"
#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/type.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/identity.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/util/log.hpp"
#include "translate_session.hpp"
#include "utils/reshape.hpp"

using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx::opset_1 {
namespace {
/// \brief      Check if termination condition is true during all Loop
///             iterations.
///             It allows to replace termination condition body output with
///             Constant.
///             As a result OV Loop shape inference is able to handle more
///             cases.
///
/// \param[in]  cond_in    boolean input to the loop body depicting loop termination condition
///
/// \param[in]  cond_out   loop termination condition computed after each iteration
///
/// \return true if termination condition is not modified during loop iterations, false otherwise.
bool is_termination_condition_always_true(const ov::Node* cond_in, const ov::Node* cond_out) {
    if (auto identity = ov::as_type<const op::v16::Identity>(cond_out)) {
        cond_out = identity->input_value(0).get_node();
    }
    return cond_in == cond_out;
}

using ParameterPtr = std::shared_ptr<ov::op::v0::Parameter>;
using InvariantInput = std::pair<ParameterPtr, ov::Output<ov::Node>>;
/// \brief Splits loop body parameters into canonical (iteration/condition/state) and invariants.
///
/// Parameters that match tensors already defined in the parent translate session are classified as
/// invariant inputs so that they can be wired via Loop::set_invariant_input, while the rest remain
/// canonical parameters that participate in Loop body state.
std::pair<ov::ParameterVector, std::vector<InvariantInput>> partition_body_parameters(
    const ov::frontend::onnx::Node& node,
    const ov::ParameterVector& params) {
    ov::ParameterVector canonical;
    canonical.reserve(params.size());
    std::vector<InvariantInput> invariants;
    invariants.reserve(params.size());

    const auto translate_session = node.get_translate_session();
    FRONT_END_OP_CONVERSION_CHECK(translate_session != nullptr,
                                  "Translate session is required to partition Loop body parameters");
    for (const auto& param : params) {
        ov::Output<ov::Node> known_input;
        // First try to look up by output names
        const auto& names = param->output(0).get_names();
        for (const auto& name : names) {
            known_input = translate_session->lookup_tensor(name);
            if (known_input.get_node() != nullptr) {
                break;
            }
        }
        // If not found by output names, try to look up by friendly name.
        // This handles the case where Model validation adds suffixes to tensor names
        // but the friendly name remains unchanged.
        if (known_input.get_node() == nullptr) {
            known_input = translate_session->lookup_tensor(param->get_friendly_name());
        }
        if (known_input.get_node() != nullptr) {
            invariants.emplace_back(param, known_input);
        } else {
            canonical.push_back(param);
        }
    }

    return {std::move(canonical), std::move(invariants)};
}
}  // namespace

ov::OutputVector loop(const ov::frontend::onnx::Node& node) {
    const auto& ng_inputs = node.get_ov_inputs();

    constexpr size_t control_inputs_count = 2;

    FRONT_END_GENERAL_CHECK(
        ng_inputs.size() >= control_inputs_count,
        "Expecting at least two canonical inputs for Loop op: trip count and termination condition");

    const ov::OutputVector loop_carried_dependencies{std::next(ng_inputs.begin(), control_inputs_count),
                                                     ng_inputs.end()};

    auto body_graph = node.get_attribute_value<std::shared_ptr<ov::Model>>("body");
    const auto& body_results = body_graph->get_results();
    ov::OutputVector body_outputs;
    body_outputs.reserve(body_results.size());
    for (const auto& res : body_results) {
        body_outputs.push_back(res->get_input_source_output(0));
    }
    auto body_inputs = body_graph->get_parameters();

    auto [canonical_inputs, invariant_inputs] = partition_body_parameters(node, body_inputs);

    // Filter out body outputs that are just passthrough of invariant parameters.
    // These can occur when the body model was translated with extra outputs for
    // tensors that are invariant inputs from the parent graph.
    std::unordered_set<ov::Node*> invariant_param_nodes;
    for (const auto& [param, _] : invariant_inputs) {
        invariant_param_nodes.insert(param.get());
    }
    ov::OutputVector filtered_body_outputs;
    filtered_body_outputs.reserve(body_outputs.size());
    for (const auto& out : body_outputs) {
        // Keep the output unless it's a direct passthrough of an invariant parameter
        if (invariant_param_nodes.count(out.get_node()) == 0) {
            filtered_body_outputs.push_back(out);
        }
    }
    body_outputs = std::move(filtered_body_outputs);

    // The InputModel for subgraphs may register parent-scope constants that are
    // also outputs of the parent graph as additional body outputs (initializer
    // declared as a body graph output without being consumed by any node).
    // The Loop body must have exactly 1 (termination cond) + node.get_outputs_size()
    // outputs, so trim trailing pass-through Constants that are not real loop
    // outputs.
    const size_t expected_body_outputs = 1 + node.get_outputs_size();
    while (body_outputs.size() > expected_body_outputs &&
           ov::is_type<v0::Constant>(body_outputs.back().get_node_shared_ptr())) {
        body_outputs.pop_back();
    }

    CHECK_VALID_NODE(node,
                     canonical_inputs.size() >= control_inputs_count &&
                         canonical_inputs.size() - control_inputs_count == loop_carried_dependencies.size(),
                     "The provided loop body graph canonical inputs size (",
                     canonical_inputs.size(),
                     "), does not match the sum of loop carried dependencies "
                     "and two mandatory inputs (",
                     loop_carried_dependencies.size() + control_inputs_count,
                     ")");

    auto iteration_param = canonical_inputs[0];
    auto condition_param = canonical_inputs[1];
    ov::ParameterVector state_parameters(canonical_inputs.begin() + control_inputs_count, canonical_inputs.end());

    const auto default_trip_count = v0::Constant::create(ov::element::i64, {1}, {-1});
    const auto true_condition = v0::Constant::create(ov::element::boolean, {1}, {true});

    // optional inputs
    ov::Output<ov::Node> trip_count;
    const auto& max_iterations_input = ng_inputs.at(0);
    const bool infinite_trip_count =
        ov::op::util::is_null(max_iterations_input) ||
        (ov::op::util::is_constant(max_iterations_input.get_node_shared_ptr()) &&
         ov::as_type_ptr<v0::Constant>(max_iterations_input.get_node_shared_ptr())->cast_vector<int64_t>()[0] ==
             std::numeric_limits<int64_t>::max());
    trip_count = infinite_trip_count ? default_trip_count : max_iterations_input;

    ov::Output<ov::Node> termination_cond;  // true means that first iteration should be run
    const auto& cond_input = ng_inputs.at(1);
    if (ov::op::util::is_null(cond_input.get_node_shared_ptr())) {
        termination_cond = true_condition;
    } else if (ov::op::util::is_constant(cond_input.get_node_shared_ptr()) &&
               !ov::as_type_ptr<v0::Constant>(cond_input.get_node_shared_ptr())->cast_vector<bool>()[0]) {
        ov::OutputVector node_outputs;
        node_outputs.reserve(loop_carried_dependencies.size() * 2);
        for (const auto& dep : loop_carried_dependencies) {
            node_outputs.push_back(dep);
        }
        for (const auto& dep : loop_carried_dependencies) {
            node_outputs.push_back(dep);
        }
        return node_outputs;
    } else {
        termination_cond = cond_input;
    }

    const int64_t concat_axis = 0;
    const auto concat_axis_const = v0::Constant::create(ov::element::i64, {1}, {concat_axis});
    // add dimension along which scan outputs will be concatenated
    for (size_t i = loop_carried_dependencies.size() + 1; i < body_outputs.size(); ++i) {
        body_outputs[i] = std::make_shared<v0::Unsqueeze>(body_outputs[i], concat_axis_const);
    }

    bool needs_condition_param = true;
    if (body_outputs.empty()) {
        body_outputs.push_back(true_condition);
        needs_condition_param = false;
    } else {
        const auto& cond_out = body_outputs[0];
        // optimization allow to improve nG Loop shape inference
        if (is_termination_condition_always_true(condition_param.get(), cond_out.get_node())) {
            body_outputs[0] = true_condition;
            needs_condition_param = false;
        }
    }

    const auto mapped = loop_carried_dependencies.size();

    // Infer loop body inputs' element type based on carried dependencies
    for (size_t i = 0; i < mapped; i++) {
        state_parameters[i]->set_element_type(loop_carried_dependencies[i].get_element_type());
        state_parameters[i]->set_partial_shape(loop_carried_dependencies[i].get_partial_shape());
    }

    CHECK_VALID_NODE(node,
                     body_outputs.size() >= 1 && body_outputs.size() - 1 >= loop_carried_dependencies.size(),
                     "The provided loop body graph outputs size (",
                     body_outputs.size(),
                     ") is smaller than number of outputs. Required at least: ",
                     loop_carried_dependencies.size() + 1);

    ov::ParameterVector body_params;
    body_params.push_back(iteration_param);
    if (needs_condition_param) {
        body_params.push_back(condition_param);
    }
    body_params.insert(body_params.end(), state_parameters.begin(), state_parameters.end());
    for (const auto& invariant : invariant_inputs) {
        body_params.push_back(invariant.first);
    }
    const auto body = std::make_shared<ov::Model>(body_outputs, body_params);
    auto loop = std::make_shared<v5::Loop>(trip_count, termination_cond);
    v5::Loop::SpecialBodyPorts spec_ports{0, 0};
    loop->set_special_body_ports(spec_ports);
    loop->set_function(body);
    if (needs_condition_param) {
        loop->set_merged_input(condition_param, termination_cond, body_outputs[0]);
    }

    // Setting up other Loop body inputs.
    auto body_inputs_it = state_parameters.begin();
    // body_outputs[0] is termination condition output
    auto body_outputs_it = std::next(body_outputs.begin(), 1);

    // Set-up loop carried dependencies and final output values
    ov::OutputVector final_values;
    for (size_t i = 0; i < mapped; ++i) {
        loop->set_merged_input(*body_inputs_it++, loop_carried_dependencies[i], *body_outputs_it);
        final_values.push_back(loop->get_iter_value(*body_outputs_it++, -1));
    }
    for (const auto& [param, value] : invariant_inputs) {
        FRONT_END_GENERAL_CHECK(value.get_node() != nullptr,
                                "Non-existent connection in body-graph to " + param->get_friendly_name());
        loop->set_invariant_input(param, value);
    }

    // Set-up scan outputs
    auto node_outputs = std::move(final_values);
    for (; body_outputs_it != body_outputs.end(); ++body_outputs_it) {
        node_outputs.push_back(loop->get_concatenated_slices(*body_outputs_it, 0, 1, 1, -1, concat_axis));
    }
    // Run shape inference for body
    loop->validate_and_infer_types();
    return node_outputs;
}
ONNX_OP("Loop", OPSET_SINCE(1), ai_onnx::opset_1::loop);
}  // namespace ov::frontend::onnx::ai_onnx::opset_1

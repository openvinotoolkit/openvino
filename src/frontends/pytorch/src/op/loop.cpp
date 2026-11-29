// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/loop.hpp"

#include <limits>
#include <map>

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/opsets/opset10.hpp"
#include "translate_session.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

OutputVector translate_loop(const NodeContext& context) {
    const auto& inputs = context.inputs();
    PYTORCH_OP_CONVERSION_CHECK(inputs.size() >= 2, "Loop must have at least 2 inputs.");
    auto loop = std::make_shared<ov::op::v5::Loop>(inputs[0], inputs[1]);
    auto decoder = context.get_decoder();
    PYTORCH_OP_CONVERSION_CHECK(decoder->get_subgraph_size() == 1, "Loop must have 1 subgraph.");
    auto subgraph_decoder = decoder->get_subgraph_decoder(0);
    auto body = context.convert_subgraph(0);
    loop->set_function(body);
    ov::op::v5::Loop::SpecialBodyPorts spec_ports{0, 0};
    loop->set_special_body_ports(spec_ports);

    // process outputs first
    auto session = context.get_session();
    auto body_results = body->get_results();
    PYTORCH_OP_CONVERSION_CHECK(body_results.size() > 0, "At least one output from loop is required - condition.");
    std::map<size_t, Output<Node>> output_idxs;
    // 0 output is condition, do not need to connect it
    for (size_t i = 1; i < body_results.size(); i++) {
        auto result = body_results[i];
        auto out_idx = session->decode_tensor_name(result->input(0).get_source_output());
        PYTORCH_OP_CONVERSION_CHECK(output_idxs.count(out_idx) == 0,
                                    "More than one body output with same tensor name.");
        output_idxs[out_idx] = result;
    }

    auto body_parameters = body->get_parameters();
    // #0 body parameter is counter;
    PYTORCH_OP_CONVERSION_CHECK(body_parameters.size() > 0, "At least one input to Loop body is required");
    // Set counter shape
    body_parameters[0]->set_partial_shape(PartialShape{});
    // #0 loop input is  trip_count, #1 loop input is condition
    // Connect other inputs
    for (size_t i = 2; i < inputs.size(); i++) {
        if (i <= subgraph_decoder->num_of_outputs()) {
            loop->set_merged_input(body_parameters[i - 1], inputs[i], body_results[i - 1]);
        } else {
            loop->set_invariant_input(body_parameters[i - 1], inputs[i]);
        }
    }
    // Connect inputs from external context
    for (auto i = inputs.size() - 1; i < body_parameters.size(); i++) {
        auto param = body_parameters[i];
        auto input_idx = session->decode_tensor_name(param->output(0));
        auto external_output = context.get_tensor_from_model_or_create_input(input_idx);
        if (output_idxs.count(input_idx)) {
            loop->set_merged_input(param, external_output, output_idxs.at(input_idx));
        } else {
            loop->set_invariant_input(param, external_output);
        }
    }

    // connect outputs
    for (size_t i = 1; i < body_results.size(); i++) {
        auto result = body_results[i];
        auto out_idx = session->decode_tensor_name(result->input(0).get_source_output());
        context.add_tensor_to_context(out_idx, loop->get_iter_value(result, -1));
    }
    loop->validate_and_infer_types();
    return {context.mark_node(loop)->outputs()};
};

namespace {
OutputVector bind_loop_subgraph(const Model& model, const OutputVector& inputs) {
    std::map<Output<Node>, Output<Node>> values;
    const auto& parameters = model.get_parameters();
    for (size_t i = 0; i < parameters.size(); ++i) {
        values.emplace(parameters[i]->output(0), inputs[i]);
    }

    for (const auto& node : model.get_ordered_ops()) {
        if (ov::is_type<ov::opset10::Parameter>(node) || ov::is_type<ov::opset10::Result>(node)) {
            continue;
        }
        OutputVector arguments;
        for (const auto& input : node->input_values()) {
            arguments.push_back(values.at(input));
        }
        const auto clone = node->clone_with_new_inputs(arguments);
        clone->set_friendly_name(node->get_friendly_name());
        for (size_t i = 0; i < node->get_output_size(); ++i) {
            values.emplace(node->output(i), clone->output(i));
        }
    }

    OutputVector outputs;
    for (const auto& result : model.get_results()) {
        outputs.push_back(values.at(result->input_value(0)));
    }
    return outputs;
}

Output<Node> evaluate_loop_condition(const Model& condition, const OutputVector& inputs) {
    auto output = bind_loop_subgraph(condition, inputs).front();
    const auto rank = output.get_partial_shape().rank();
    if (rank.is_static() && rank.get_length() > 0) {
        output = std::make_shared<ov::opset10::Squeeze>(output);
    }
    return output;
}
}  // namespace

OutputVector translate_while_loop_fx(const NodeContext& context) {
    const auto decoder = context.get_decoder();
    PYTORCH_OP_CONVERSION_CHECK(decoder->get_subgraph_size() == 2,
                                "while_loop must have condition and body subgraphs.");

    const auto inputs = context.inputs();
    const auto cond_model = context.convert_subgraph(0);
    const auto body_model = context.convert_subgraph(1);
    PYTORCH_OP_CONVERSION_CHECK(cond_model->get_results().size() == 1, "while_loop condition must return one value.");
    PYTORCH_OP_CONVERSION_CHECK(cond_model->get_parameters().size() == inputs.size() &&
                                   body_model->get_parameters().size() == inputs.size(),
                                "while_loop subgraph parameters must match the loop inputs.");

    // The FX decoder unpacks both tuples in order: carried inputs, then captures.
    // Only the carried inputs have corresponding body results.
    const size_t num_carried = body_model->get_results().size();
    PYTORCH_OP_CONVERSION_CHECK(num_carried > 0 && num_carried <= inputs.size(),
                                "while_loop body must return one value per carried input.");

    ParameterVector loop_parameters{std::make_shared<ov::opset10::Parameter>(element::i64, PartialShape{})};
    OutputVector loop_inputs;
    for (const auto& input : inputs) {
        auto parameter = std::make_shared<ov::opset10::Parameter>(input.get_element_type(), input.get_partial_shape());
        loop_inputs.push_back(parameter->output(0));
        loop_parameters.push_back(std::move(parameter));
    }

    const auto updates = bind_loop_subgraph(*body_model, loop_inputs);
    auto next_cond_inputs = updates;
    next_cond_inputs.insert(next_cond_inputs.end(), loop_inputs.begin() + num_carried, loop_inputs.end());

    ResultVector loop_results{
        std::make_shared<ov::opset10::Result>(evaluate_loop_condition(*cond_model, next_cond_inputs))};
    for (const auto& update : updates) {
        loop_results.push_back(std::make_shared<ov::opset10::Result>(update));
    }

    const auto trip_count =
        ov::opset10::Constant::create(element::i64, Shape{}, {std::numeric_limits<int32_t>::max()});
    auto loop = std::make_shared<ov::op::v5::Loop>(trip_count, evaluate_loop_condition(*cond_model, inputs));
    loop->set_function(std::make_shared<Model>(loop_results, loop_parameters, "while_loop_body"));
    loop->set_special_body_ports({0, 0});

    OutputVector outputs;
    for (size_t i = 0; i < num_carried; ++i) {
        loop->set_merged_input(loop_parameters[i + 1], inputs[i], loop_results[i + 1]);
    }
    for (size_t i = num_carried; i < inputs.size(); ++i) {
        loop->set_invariant_input(loop_parameters[i + 1], inputs[i]);
    }
    for (size_t i = 0; i < num_carried; ++i) {
        outputs.push_back(loop->get_iter_value(loop_results[i + 1], -1));
    }

    loop->validate_and_infer_types();
    context.mark_node(loop);
    // FX represents the carried results as a tuple consumed by getitem.
    return {context.mark_node(make_list_construct(outputs))};
}

}  // namespace ov::frontend::pytorch::op

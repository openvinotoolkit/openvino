// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "sequence_lengths_runtime_check.hpp"

#include <cstddef>
#include <memory>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gru_sequence.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/lstm_sequence.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_logical_and.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/rnn_sequence.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"
#include "utils/rt_info/memory_formats_attribute.hpp"

namespace ov::intel_cpu {
namespace {

// Marks the sequence of the native branch: its lengths are equal to T, but this can't be always proven by its inputs.
constexpr const char* FullLengthsAttr = "fullSequenceLengths";

// Port of sequence_lengths. The ports before it are X and the initial states, the ports after it are W, R and B.
size_t get_lengths_port(const std::shared_ptr<const ov::Node>& sequence) {
    return ov::is_type<ov::op::v5::LSTMSequence>(sequence) ? 3 : 2;
}

// Returns the element of the shape of `data` at `axis` as a 1D tensor with one element.
std::shared_ptr<ov::Node> get_dimension(const ov::Output<ov::Node>& data, size_t axis, const ov::element::Type& type) {
    const auto shape = std::make_shared<ov::op::v3::ShapeOf>(data, type);
    const auto index = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {axis});
    const auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    return std::make_shared<ov::op::v8::Gather>(shape, index, gather_axis);
}

// Copies a constant subgraph, so that each body owns its nodes. Constant copies share the data buffer.
ov::Output<ov::Node> clone_constant_path(const ov::Output<ov::Node>& output) {
    const auto& node = output.get_node_shared_ptr();
    ov::OutputVector inputs;
    for (const auto& input : node->input_values()) {
        inputs.push_back(clone_constant_path(input));
    }
    const auto clone = node->clone_with_new_inputs(inputs);
    clone->set_friendly_name(node->get_friendly_name());
    ov::copy_runtime_info(node, clone);
    return clone->output(output.get_index());
}

struct Branch {
    ov::ParameterVector params;  // one per input up to sequence_lengths; nullptr if the input isn't used
    ov::ResultVector results;
    std::shared_ptr<ov::Node> sequence;
    std::shared_ptr<ov::Model> body;
};

Branch make_branch(const std::shared_ptr<ov::Node>& sequence, bool full_lengths) {
    const auto lengths_port = get_lengths_port(sequence);
    Branch branch;
    ov::OutputVector inputs;
    ov::ParameterVector used_params;

    for (size_t i = 0; i < sequence->get_input_size(); i++) {
        if (i > lengths_port) {
            inputs.push_back(clone_constant_path(sequence->input_value(i)));
            continue;
        }
        if (i == lengths_port && full_lengths) {
            // All lengths are equal to T in this branch, so they are taken from the shape of X.
            const auto& X = inputs[0];
            const auto type = sequence->get_input_element_type(i);
            inputs.push_back(
                std::make_shared<ov::op::v3::Broadcast>(get_dimension(X, 1, type), get_dimension(X, 0, type)));
            branch.params.push_back(nullptr);
            continue;
        }
        const auto param = std::make_shared<ov::op::v0::Parameter>(sequence->get_input_element_type(i),
                                                                   sequence->get_input_partial_shape(i));
        inputs.push_back(param);
        branch.params.push_back(param);
        used_params.push_back(param);
    }

    branch.sequence = sequence->clone_with_new_inputs(inputs);
    branch.sequence->set_friendly_name(sequence->get_friendly_name());
    for (const auto& output : branch.sequence->outputs()) {
        branch.results.push_back(std::make_shared<ov::op::v0::Result>(output));
    }
    branch.body = std::make_shared<ov::Model>(branch.results, used_params);
    return branch;
}

// The memory format hints describe the ports of the native RNN node, so they don't fit any other node.
void copy_runtime_info_without_formats(const std::shared_ptr<ov::Node>& from, const std::shared_ptr<ov::Node>& to) {
    ov::copy_runtime_info(from, to);
    to->get_rt_info().erase(InputMemoryFormats::get_type_info_static());
    to->get_rt_info().erase(OutputMemoryFormats::get_type_info_static());
}

}  // namespace

bool may_have_short_sequences(const std::shared_ptr<const ov::Node>& sequence) {
    if (!ov::is_type_any_of<ov::op::v5::LSTMSequence, ov::op::v5::GRUSequence, ov::op::v5::RNNSequence>(sequence)) {
        return false;
    }
    if (sequence->get_rt_info().count(FullLengthsAttr) > 0) {
        return false;
    }
    const auto& data_shape = sequence->get_input_partial_shape(0);
    return data_shape.rank().is_static() && data_shape.is_dynamic() &&
           ov::op::util::is_seq_len_provided(sequence->get_input_node_shared_ptr(0),
                                             sequence->get_input_node_shared_ptr(get_lengths_port(sequence)));
}

SequenceLengthsRuntimeCheck::SequenceLengthsRuntimeCheck() {
    MATCHER_SCOPE(SequenceLengthsRuntimeCheck);
    const auto sequence_m =
        ov::pass::pattern::wrap_type<ov::op::v5::LSTMSequence, ov::op::v5::GRUSequence, ov::op::v5::RNNSequence>();

    const ov::matcher_pass_callback callback = [this](ov::pass::pattern::Matcher& m) {
        const auto sequence = m.get_match_root();
        if (transformation_callback(sequence) || !may_have_short_sequences(sequence)) {
            return false;
        }

        const auto lengths_port = get_lengths_port(sequence);
        const auto X = sequence->input_value(0);
        const auto lengths = sequence->input_value(lengths_port);
        if (ov::is_type<ov::op::v0::Constant>(lengths.get_node()) && X.get_partial_shape()[1].is_static()) {
            // The lengths are already known to be short, so there is nothing to select at runtime.
            return false;
        }

        const auto max_length = get_dimension(X, 1, lengths.get_element_type());
        const auto is_full = std::make_shared<ov::op::v1::Equal>(lengths, max_length);
        const auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        const auto all_full = std::make_shared<ov::op::v1::ReduceLogicalAnd>(is_full, axis, false);

        const auto native = make_branch(sequence, true);
        const auto loop = make_branch(sequence, false);
        ov::copy_runtime_info(sequence, native.sequence);
        native.sequence->get_rt_info()[FullLengthsAttr] = true;
        copy_runtime_info_without_formats(sequence, loop.sequence);

        const auto if_op = std::make_shared<ov::op::v8::If>(all_full);
        if_op->set_then_body(native.body);
        if_op->set_else_body(loop.body);
        for (size_t i = 0; i <= lengths_port; i++) {
            if_op->set_input(sequence->input_value(i), native.params[i], loop.params[i]);
        }
        for (size_t i = 0; i < sequence->get_output_size(); i++) {
            if_op->set_output(native.results[i], loop.results[i]);
        }
        if_op->validate_and_infer_types();

        if_op->set_friendly_name(sequence->get_friendly_name());
        copy_runtime_info_without_formats(sequence, if_op);
        ov::replace_node(sequence, if_op);
        return true;
    };

    const auto m = std::make_shared<ov::pass::pattern::Matcher>(sequence_m, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::intel_cpu

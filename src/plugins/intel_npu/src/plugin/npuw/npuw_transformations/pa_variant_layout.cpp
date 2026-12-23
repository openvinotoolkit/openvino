// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pa_variant_layout.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "../llm_compiled_model_utils.hpp"
#include "../util.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/op_types.hpp"

namespace {

// The Constant a Reshape to `shape` takes, whose one dynamic dimension is the
// token count.
std::shared_ptr<ov::Node> reshape_const_for(const ov::PartialShape& shape) {
    std::vector<int64_t> target;
    for (const auto& dim : shape) {
        target.push_back(dim.is_static() ? dim.get_length() : -1);
    }
    OPENVINO_ASSERT(std::count(target.begin(), target.end(), -1) == 1,
                    "PA: the tokens are not the one dynamic dimension");
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{target.size()}, target);
}

// A copy of the source's producers without rt_info, or none when a model
// input or a PA op feeds it.
std::shared_ptr<ov::Node> copy_constant_only(const ov::Output<ov::Node>& source) {
    const auto& node = source.get_node_shared_ptr();
    if (ov::op::util::is_parameter(node) || ov::is_type<ov::op::PagedAttentionExtension>(node) ||
        (node->get_input_size() == 0 && !ov::op::util::is_constant(node))) {
        return nullptr;
    }
    ov::OutputVector args;
    for (const auto& input : node->input_values()) {
        const auto copy = copy_constant_only(input);
        if (!copy) {
            return nullptr;
        }
        args.push_back(copy->output(input.get_index()));
    }
    return node->clone_with_new_inputs(args);
}

// get_constant_from_source skips a chain with a decompression Convert, such as
// the Convert(f16 Constant) scale of f16 IRs. Its copy without rt_info folds.
std::shared_ptr<ov::op::v0::Constant> fold_constant_only(const ov::Output<ov::Node>& source) {
    if (auto folded = ov::util::get_constant_from_source(source)) {
        return folded;
    }
    const auto copy = copy_constant_only(source);
    return copy ? ov::util::get_constant_from_source(copy->output(source.get_index())) : nullptr;
}

}  // anonymous namespace

bool ov::npuw::PAVariantLayout::run_on_model(const std::shared_ptr<ov::Model>& model) {
    // Gemma models take an embedding per layer for every token, [tokens, 1, layers, embedding size].
    // The model has these dimensions all dynamic, which the shapes after them inherit, so the
    // last two are pinned first, to those of what reads the input.
    if (ov::npuw::util::has_input(model, "per_layer_inputs")) {
        const auto param =
            ov::as_type_ptr<ov::op::v0::Parameter>(model->input("per_layer_inputs").get_node_shared_ptr());
        const auto readers = param->output(0).get_target_inputs();
        const auto shape =
            readers.empty() ? ov::PartialShape::dynamic() : readers.begin()->get_node()->get_output_partial_shape(0);
        OPENVINO_ASSERT(shape.rank() == 4 && shape[2].is_static() && shape[3].is_static(),
                        "PA: per_layer_inputs are not read as [tokens, 1, layers, embedding size]");
        param->set_partial_shape(ov::PartialShape{-1, 1, shape[2], shape[3]});
        model->validate_nodes_and_infer_types();
    }

    // Gemma-3 takes token types as [tokens, 1], which the model may leave all dynamic, and
    // sizes its layers from them. The 1 is pinned first, so the layers keep one token per row.
    if (ov::npuw::util::has_input(model, "token_type_ids")) {
        const auto param =
            ov::as_type_ptr<ov::op::v0::Parameter>(model->input("token_type_ids").get_node_shared_ptr());
        const auto& rank = param->get_partial_shape().rank();
        OPENVINO_ASSERT(rank == 1 || rank == 2, "PA: token_type_ids are neither [tokens] nor [tokens, 1]");
        if (rank == 2) {
            param->set_partial_shape(ov::PartialShape{-1, 1});
            model->validate_nodes_and_infer_types();
        }
    }

    // The inputs that stay token-first, with the shapes they have for it.
    std::vector<std::pair<ov::Input<ov::Node>, ov::PartialShape>> token_first;
    for (const auto& node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::PagedAttentionExtension>(node)) {
            continue;
        }
        // Queries, keys and values: [tokens, heads * head_size].
        for (const auto i : {util::PAInput::Query, util::PAInput::Key, util::PAInput::Value}) {
            token_first.emplace_back(node->input(i), node->get_input_partial_shape(i));
        }
        // Gemma-3 computes the sliding window of its local layers from Constants
        // and gives its global layers a Constant. NPUW folds the PA blocks of
        // all of them into one body, which takes a setting from every call only
        // when each call has it as a Constant. So a setting computed from
        // Constants becomes one.
        for (std::size_t i = util::PAInput::Scale; i < node->get_input_size(); ++i) {
            if (const auto value = fold_constant_only(node->input_value(i))) {
                node->input(i).replace_source_output(value);
            }
        }
        // Token types from the model input: [tokens] or [tokens, 1].
        if (node->get_input_size() > util::PAInput::TokenTypeIds &&
            !ov::op::util::is_constant(node->get_input_node_ptr(util::PAInput::TokenTypeIds))) {
            const auto rank = node->get_input_partial_shape(util::PAInput::TokenTypeIds).rank();
            OPENVINO_ASSERT(rank == 1 || rank == 2, "PA: the PA op takes token types neither as [tokens] nor [tokens, 1]");
            token_first.emplace_back(node->input(util::PAInput::TokenTypeIds),
                                     rank == 1 ? ov::PartialShape{-1} : ov::PartialShape{-1, 1});
        }
        // The result returns to the layers through a Reshape. Its target was
        // [tokens, 1, heads, head_size] and becomes [1, tokens, heads, head_size].
        for (const auto& reader : node->output(0).get_target_inputs()) {
            auto shape = reader.get_node()->get_output_partial_shape(0);
            OPENVINO_ASSERT(ov::is_type<ov::op::v1::Reshape>(reader.get_node()) && shape.size() == 4 && shape[1] == 1,
                            "PA: the PA result is not reshaped to [tokens, 1, heads, head_size]");
            std::swap(shape[0], shape[1]);
            reader.get_node()->input(1).replace_source_output(reshape_const_for(shape));
            // The Transpose that follows shares its order with the ones before
            // the PA op, which are in another block of a variant. It takes its own.
            for (const auto& transpose : reader.get_node()->output(0).get_target_inputs()) {
                if (ov::is_type<ov::op::v1::Transpose>(transpose.get_node())) {
                    const auto order = transpose.get_node()->input_value(1).get_node_shared_ptr();
                    transpose.get_node()->input(1).replace_source_output(
                        order->clone_with_new_inputs(order->input_values()));
                }
            }
        }
    }
    // The Gather of the sampled rows: [tokens, 1, hidden].
    ov::Dimension hidden;
    for (const auto& reader : model->input("sampled_tokens_indices").get_target_inputs()) {
        const auto gather = ov::as_type<ov::op::v8::Gather>(reader.get_node());
        OPENVINO_ASSERT(gather && gather->get_axis() == 0, "PA: the sampled rows are not gathered by the token");
        const auto& shape = reader.get_node()->get_input_partial_shape(0);
        token_first.emplace_back(reader.get_node()->input(0), shape);
        if (shape.rank() == 3) {
            hidden = shape[2];
        }
    }

    // The tokens come as ids, or in a VLM as embeddings of the width the layers
    // keep up to the LM head, and the static variants need that width.
    for (const char* name : {"input_ids", "inputs_embeds", "position_ids"}) {
        if (!ov::npuw::util::has_input(model, name)) {
            continue;
        }
        const auto param = ov::as_type_ptr<ov::op::v0::Parameter>(model->input(name).get_node_shared_ptr());
        ov::PartialShape shape{1, -1};
        if (std::string(name) == "inputs_embeds") {
            shape.push_back(hidden);
        }
        for (const auto& unsqueeze : param->output(0).get_target_inputs()) {
            const auto& unsqueezed = unsqueeze.get_node()->get_output_partial_shape(0);
            OPENVINO_ASSERT(ov::is_type<ov::op::v0::Unsqueeze>(unsqueeze.get_node()) &&
                                unsqueezed.size() == shape.size() && unsqueezed[1] == 1,
                            "PA: the tokens are not unsqueezed to [tokens, 1, ...]");
            for (const auto& reader : unsqueeze.get_node()->output(0).get_target_inputs()) {
                reader.replace_source_output(param->output(0));
            }
        }
        param->set_partial_shape(shape);
    }
    // The token types take their tokens second as well: [tokens, 1] is the memory of [1, tokens].
    if (ov::npuw::util::has_input(model, "token_type_ids")) {
        const auto param =
            ov::as_type_ptr<ov::op::v0::Parameter>(model->input("token_type_ids").get_node_shared_ptr());
        param->set_partial_shape(ov::PartialShape{1, -1});
        for (const auto& reader : param->output(0).get_target_inputs()) {
            if (ov::is_type<ov::op::v0::Unsqueeze>(reader.get_node())) {
                for (const auto& unsqueezed : reader.get_node()->output(0).get_target_inputs()) {
                    unsqueezed.replace_source_output(param->output(0));
                }
            }
        }
    }
    // The per-layer embeddings pinned above take their tokens second too.
    if (ov::npuw::util::has_input(model, "per_layer_inputs")) {
        const auto param =
            ov::as_type_ptr<ov::op::v0::Parameter>(model->input("per_layer_inputs").get_node_shared_ptr());
        auto shape = param->get_partial_shape();
        std::swap(shape[0], shape[1]);
        param->set_partial_shape(shape);
    }
    for (const auto& [input, shape] : token_first) {
        const auto target = reshape_const_for(shape);
        input.replace_source_output(std::make_shared<ov::op::v1::Reshape>(input.get_source_output(), target, false));
    }
    model->validate_nodes_and_infer_types();
    return true;
}

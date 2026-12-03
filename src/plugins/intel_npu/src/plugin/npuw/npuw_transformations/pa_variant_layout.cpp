// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pa_variant_layout.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "../llm_compiled_model_utils.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/transpose.hpp"

namespace {

// The target of a Reshape to `shape`, whose one dynamic dimension is the
// token count, or none if it has no such single dimension.
std::shared_ptr<ov::Node> reshape_target(const ov::PartialShape& shape) {
    if (shape.rank().is_dynamic()) {
        return nullptr;
    }
    std::vector<int64_t> target;
    for (const auto& dim : shape) {
        target.push_back(dim.is_static() ? dim.get_length() : -1);
    }
    if (std::count(target.begin(), target.end(), -1) != 1) {
        return nullptr;
    }
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{target.size()}, target);
}

bool same_value(const ov::op::v0::Constant& a, const ov::op::v0::Constant& b) {
    return a.get_element_type() == b.get_element_type() && a.get_shape() == b.get_shape() &&
           std::memcmp(a.get_data_ptr(), b.get_data_ptr(), a.get_byte_size()) == 0;
}

}  // anonymous namespace

bool ov::npuw::PAVariantLayout::run_on_model(const std::shared_ptr<ov::Model>& model) {
    // Per-layer embeddings, as Gemma models take them, come as [tokens, 1, layers, size]
    // and meet a projection of the layers of that shape. SDPAToPagedAttention leaves
    // them all dynamic, which the shapes after them inherit, so they are pinned first.
    if (ov::npuw::util::has_input(model, "per_layer_inputs")) {
        const auto param =
            ov::as_type_ptr<ov::op::v0::Parameter>(model->input("per_layer_inputs").get_node_shared_ptr());
        auto shape = param->get_partial_shape();
        if (shape.rank() != 4) {
            return false;
        }
        for (const auto& reader : param->output(0).get_target_inputs()) {
            const auto& node = *reader.get_node();
            if (node.get_input_size() != 2) {
                return false;
            }
            const auto& projection = node.get_input_partial_shape(1 - reader.get_index());
            if (projection.rank() != 4) {
                return false;
            }
            for (std::size_t i = 2; i < 4; ++i) {
                if (shape[i].is_dynamic()) {
                    shape[i] = projection[i];
                }
            }
        }
        if (shape[2].is_dynamic() || shape[3].is_dynamic()) {
            return false;
        }
        param->set_partial_shape(ov::PartialShape{-1, 1, shape[2], shape[3]});
        model->validate_nodes_and_infer_types();
    }

    // The inputs that stay token-first, with the shapes they have for it.
    std::vector<std::pair<ov::Input<ov::Node>, ov::PartialShape>> token_first;
    std::vector<std::shared_ptr<ov::Node>> pa_ops;
    for (const auto& node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::PagedAttentionExtension>(node)) {
            continue;
        }
        pa_ops.push_back(node);
        // Queries, keys and values: [tokens, heads * head_size].
        for (std::size_t i = 0; i < 3; ++i) {
            token_first.emplace_back(node->input(i), node->get_input_partial_shape(i));
        }
        // The settings a PA op computes from Constants become Constants. A
        // model with sliding window attention has such a window in some layers
        // and a Constant in the others, and the PA blocks must be alike to fold.
        for (std::size_t i = 3; i < node->get_input_size(); ++i) {
            if (const auto value = ov::util::get_constant_from_source(node->input_value(i))) {
                node->input(i).replace_source_output(value);
            }
        }
        // The result returns to the layers through a Reshape to
        // [tokens, 1, heads, head_size], now to [1, tokens, heads, head_size].
        for (const auto& reader : node->output(0).get_target_inputs()) {
            auto shape = reader.get_node()->get_output_partial_shape(0);
            if (!ov::is_type<ov::op::v1::Reshape>(reader.get_node()) || shape.size() != 4 || shape[1] != 1) {
                return false;
            }
            std::swap(shape[0], shape[1]);
            const auto target = reshape_target(shape);
            if (!target) {
                return false;
            }
            reader.get_node()->input(1).replace_source_output(target);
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
        if (!ov::is_type<ov::op::v8::Gather>(reader.get_node())) {
            return false;
        }
        const auto& shape = reader.get_node()->get_input_partial_shape(0);
        token_first.emplace_back(reader.get_node()->input(0), shape);
        if (shape.rank() == 3) {
            hidden = shape[2];
        }
    }

    // Settings alike in every layer become one Constant, which the folded PA
    // block keeps in its body.
    for (std::size_t i = 3; !pa_ops.empty() && i < pa_ops.front()->get_input_size(); ++i) {
        const auto first = ov::as_type_ptr<ov::op::v0::Constant>(pa_ops.front()->get_input_node_shared_ptr(i));
        const auto alike = [&](const std::shared_ptr<ov::Node>& op) {
            const auto setting = ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(i));
            return setting && same_value(*setting, *first);
        };
        if (!first || !std::all_of(pa_ops.begin(), pa_ops.end(), alike)) {
            continue;
        }
        for (const auto& op : pa_ops) {
            op->input(i).replace_source_output(first);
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
            if (param->get_partial_shape().rank() != 2 || hidden.is_dynamic()) {
                return false;
            }
            shape.push_back(hidden);
        } else if (param->get_partial_shape().rank() != 1) {
            return false;
        }
        param->set_partial_shape(shape);
        for (const auto& unsqueeze : param->output(0).get_target_inputs()) {
            for (const auto& reader : unsqueeze.get_node()->output(0).get_target_inputs()) {
                reader.replace_source_output(param->output(0));
            }
        }
    }
    // Per-layer embeddings, set to [1, tokens, layers, size] as pinned above.
    if (ov::npuw::util::has_input(model, "per_layer_inputs")) {
        auto shape = model->input("per_layer_inputs").get_partial_shape();
        std::swap(shape[0], shape[1]);
        ov::as_type_ptr<ov::op::v0::Parameter>(model->input("per_layer_inputs").get_node_shared_ptr())
            ->set_partial_shape(shape);
    }
    for (const auto& [input, shape] : token_first) {
        const auto target = reshape_target(shape);
        if (!target) {
            return false;
        }
        input.replace_source_output(std::make_shared<ov::op::v1::Reshape>(input.get_source_output(), target, false));
    }
    model->validate_nodes_and_infer_types();
    return true;
}

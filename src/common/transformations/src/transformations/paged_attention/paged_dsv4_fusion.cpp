// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/paged_attention/paged_dsv4_fusion.hpp"

#include <map>
#include <memory>

#include "itt.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/dsv4_attention.hpp"
#include "openvino/op/dsv4_compressor.hpp"
#include "openvino/op/dsv4_indexer.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/assign_base.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"

namespace ov::pass {
namespace {

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v8 = ov::op::v8;
using namespace ov::op::internal;

// The producer of `value` behind reshapes and conversions.
std::shared_ptr<Node> source_of(const Output<Node>& value) {
    auto node = value.get_node_shared_ptr();
    while (ov::is_type_any_of<v1::Reshape, v0::Squeeze, v0::Unsqueeze, v0::Convert>(node))
        node = node->get_input_node_shared_ptr(0);
    return node;
}

// The variable read by `value`, directly or through the beam Gather.
std::shared_ptr<ov::op::util::ReadValueBase> state_of(const Output<Node>& value) {
    auto node = source_of(value);
    if (ov::is_type<ov::op::util::GatherBase>(node))
        node = source_of(node->input_value(0));
    return ov::as_type_ptr<ov::op::util::ReadValueBase>(node);
}

// Whether `value` reaches an Assign of the variable, possibly through reshapes.
bool assigns(const Output<Node>& value, const std::string& variable_id) {
    for (const auto& input : value.get_target_inputs()) {
        const auto node = input.get_node();
        if (const auto assign = ov::as_type<ov::op::util::AssignBase>(node)) {
            if (assign->get_variable_id() == variable_id)
                return true;
        } else if (ov::is_type_any_of<v1::Reshape, v0::Squeeze, v0::Unsqueeze, v0::Convert>(node) &&
                   assigns(node->output(0), variable_id)) {
            return true;
        }
    }
    return false;
}

// [B, T, ...] -> [B * T, ...]; the trailing dimensions must be static.
Output<Node> flatten(const Output<Node>& value) {
    const auto& shape = value.get_partial_shape();
    OPENVINO_ASSERT(shape.rank().is_static() && shape.size() >= 2, "PagedDSV4Fusion: ", value, " needs [B, T, ...]");
    std::vector<int64_t> target{-1};
    for (size_t i = 2; i < shape.size(); ++i) {
        OPENVINO_ASSERT(shape[i].is_static(), "PagedDSV4Fusion: ", value, " needs static trailing dimensions");
        target.push_back(shape[i].get_length());
    }
    return std::make_shared<v1::Reshape>(value,
                                         v0::Constant::create(element::i64, Shape{target.size()}, target),
                                         false);
}

// [B * T, ...] -> [B, T, ...] with B and T of `like`.
Output<Node> unflatten(const Output<Node>& value, const Output<Node>& like) {
    const auto& shape = value.get_partial_shape();
    std::vector<int64_t> rest;
    for (size_t i = 1; i < shape.size(); ++i)
        rest.push_back(shape[i].get_length());
    const auto leading = std::make_shared<v8::Gather>(std::make_shared<v3::ShapeOf>(like, element::i64),
                                                      v0::Constant::create(element::i64, Shape{2}, {0, 1}),
                                                      v0::Constant::create(element::i64, Shape{}, {0}));
    const auto target = std::make_shared<v0::Concat>(
        OutputVector{leading, v0::Constant::create(element::i64, Shape{rest.size()}, rest)},
        0);
    return std::make_shared<v1::Reshape>(value, target, false);
}

Output<Node> add_batch(const Output<Node>& value) {
    return std::make_shared<v0::Unsqueeze>(value, v0::Constant::create(element::i64, {1}, {0}));
}

int64_t static_last(const Output<Node>& value) {
    const auto& shape = value.get_partial_shape();
    OPENVINO_ASSERT(shape.rank().is_static() && shape[shape.size() - 1].is_static(),
                    "PagedDSV4Fusion: ",
                    value,
                    " needs a static last dimension");
    return shape[shape.size() - 1].get_length();
}

struct CompCache {
    std::shared_ptr<v0::Parameter> cache;
    Output<Node> new_rows;
    Output<Node> no_rows;
    bool written = false;

    [[nodiscard]] Output<Node> rows() const {
        return written ? no_rows : new_rows;
    }
};

}  // namespace

PagedDSV4Fusion::PagedDSV4Fusion(paged_attention::PaParams& pa_params,
                                 std::unordered_set<std::string>& var_ids_to_remove)
    : m_params(pa_params),
      m_var_ids_to_remove(var_ids_to_remove) {}

bool PagedDSV4Fusion::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(PagedDSV4Fusion);
    std::vector<std::shared_ptr<Node>> ops;
    for (const auto& node : model->get_ordered_ops())
        if (ov::is_type_any_of<DSV4Compressor, DSV4Indexer, DSV4Attention>(node))
            ops.push_back(node);
    if (ops.empty())
        return false;

    OutputVector paging;
    for (const auto* name : {"past_lens", "subsequence_begins", "block_indices", "block_indices_begins"})
        paging.push_back(m_params.add(name, element::i32, PartialShape{-1}));

    // Flattened query and key inputs followed by the paging inputs.
    const auto paged_inputs = [&](const std::shared_ptr<Node>& op) {
        OutputVector inputs{flatten(op->input_value(0)), flatten(op->input_value(1))};
        inputs.insert(inputs.end(), paging.begin(), paging.end());
        return inputs;
    };
    const auto drop_state = [&](const Output<Node>& value, const char* what) {
        const auto state = state_of(value);
        OPENVINO_ASSERT(state, "PagedDSV4Fusion: ", what, " must be a variable");
        m_var_ids_to_remove.insert(state->get_variable_id());
    };

    size_t compressors = 0, attentions = 0;
    std::map<Node*, CompCache> comp_caches;
    const auto cache_param = [&](const std::string& name, element::Type type, int64_t width) {
        auto param = m_params.add(name, type, PartialShape{-1, 1, -1, width});
        enable_keep_const_precision(param);
        return param;
    };
    // The paged cache of the compressed rows read by an indexer or an attention.
    const auto comp_cache = [&](const Output<Node>& rows) -> CompCache& {
        const auto concat = ov::as_type_ptr<v0::Concat>(source_of(rows));
        OPENVINO_ASSERT(concat && concat->get_input_size() == 2, "PagedDSV4Fusion: compressed rows must be a Concat");
        auto& entry = comp_caches[concat.get()];
        if (!entry.cache) {
            const auto state = state_of(concat->input_value(0));
            OPENVINO_ASSERT(state && assigns(concat->output(0), state->get_variable_id()),
                            "PagedDSV4Fusion: compressed rows must grow a variable");
            m_var_ids_to_remove.insert(state->get_variable_id());
            const auto width = static_last(rows);
            entry.cache = cache_param("dsv4_comp_cache." + std::to_string(comp_caches.size() - 1),
                                      rows.get_element_type(),
                                      width);
            entry.new_rows = std::make_shared<v1::Reshape>(
                concat->input_value(1),
                v0::Constant::create(element::i64, Shape{2}, std::vector<int64_t>{-1, width}),
                false);
            entry.no_rows =
                std::make_shared<v0::Constant>(rows.get_element_type(), Shape{0, static_cast<size_t>(width)});
        }
        return entry;
    };

    for (const auto& node : ops) {
        std::shared_ptr<Node> paged;
        OutputVector replaced;
        if (const auto op = ov::as_type_ptr<DSV4Compressor>(node)) {
            drop_state(op->input_value(3), "the compressor carry");
            const auto width = static_last(op->input_value(0));
            auto inputs = paged_inputs(op);
            inputs.push_back(cache_param("dsv4_compress_cache." + std::to_string(compressors++),
                                         op->get_input_element_type(3),
                                         2 * width));
            paged = std::make_shared<PagedDSV4Compressor>(inputs, op->get_ratio());
            replaced = {add_batch(paged->output(0)), add_batch(paged->output(1))};
        } else if (const auto op = ov::as_type_ptr<DSV4Indexer>(node)) {
            const auto& comp = comp_cache(op->input_value(2));
            auto inputs = paged_inputs(op);
            inputs.push_back(comp.cache);
            inputs.push_back(comp.rows());
            if (op->get_input_size() == 5)
                inputs.push_back(flatten(op->input_value(4)));
            paged = std::make_shared<PagedDSV4Indexer>(inputs, op->get_config());
            for (const auto& output : paged->outputs())
                replaced.push_back(unflatten(output, op->input_value(0)));
        } else if (const auto op = ov::as_type_ptr<DSV4Attention>(node)) {
            drop_state(op->input_value(2), "the raw keys");
            const auto width = static_last(op->input_value(1));
            auto inputs = paged_inputs(op);
            inputs.push_back(
                cache_param("dsv4_raw_cache." + std::to_string(attentions++), op->get_input_element_type(2), width));
            if (op->get_config().ratio > 0) {
                auto& comp = comp_cache(op->input_value(3));
                inputs.push_back(comp.cache);
                inputs.push_back(comp.rows());
                comp.written = true;
            } else {
                const auto type = op->get_input_element_type(3);
                const auto row_width = static_cast<size_t>(static_last(op->input_value(3)));
                inputs.push_back(std::make_shared<v0::Constant>(type, Shape{0, 1, 1, row_width}));
                inputs.push_back(std::make_shared<v0::Constant>(type, Shape{0, row_width}));
            }
            inputs.push_back(flatten(op->input_value(4)));
            inputs.push_back(op->input_value(5));
            paged = std::make_shared<PagedDSV4Attention>(inputs, op->get_config());
            replaced = {unflatten(paged->output(0), op->input_value(0))};
        }
        paged->set_friendly_name(node->get_friendly_name());
        ov::copy_runtime_info(node, paged);
        for (size_t i = 0; i < replaced.size(); ++i)
            node->output(i).replace(replaced[i]);
    }
    return true;
}

}  // namespace ov::pass

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>
#include <string>
#include <vector>

#include "crop_inst.h"
#include "pass_manager.h"
#include "program_node.h"
#include "reorder_inst.h"

using namespace cldnn;

namespace {

bool has_padding(const layout& l) {
    return l.data_padding || l.data_padding.is_dynamic();
}

// to_tensor_desc() (ops/external_op.cpp) rejects a dynamic rank when the program is built, so dependencies of
// dense-I/O nodes have a static rank.
bool has_dense_format(const layout& l) {
    return l.format == format::get_default_format(l.get_rank());
}

// An in-place crop is a (possibly runtime-only) padded view of its input
bool is_in_place_crop(const program_node& node) {
    return node.is_type<crop>() && node.can_be_optimized();
}

// Nodes that require dense I/O read their inputs and write their outputs as dense arrays in the default format:
// padded inputs are copied by a dense reorder, padded outputs are written densely and copied back by a padding reorder.
void legalize_inputs(program& p, program_node& node) {
    for (size_t i = 0; i < node.get_dependencies().size(); i++) {
        const auto [dep, port] = node.get_dependency_with_port(i);
        auto dense_layout = dep->get_output_layout(false, port);
        if (!has_padding(dense_layout) && !is_in_place_crop(*dep) && has_dense_format(dense_layout)) {
            continue;
        }
        dense_layout.data_padding = padding{};
        dense_layout.format = format::get_default_format(dense_layout.get_rank());
        // The id contains the output port and the input index: one dependency may be connected to several inputs
        auto reorder_node = std::make_shared<reorder>(dep->id() + "_out" + std::to_string(port) + "_dense_reorder_" + node.id() + "_in" + std::to_string(i),
                                                      input_info(dep->id(), port),
                                                      dense_layout);
        auto& new_reorder = p.get_or_create(reorder_node);
        p.add_intermediate(new_reorder, node, i);
        new_reorder.recalc_output_layouts(false);
    }
}

void legalize_outputs(program& p, program_node& node) {
    for (size_t port = 0; port < node.get_outputs_count(); port++) {
        auto padded_layout = node.get_output_layout(false, port);
        if (!has_padding(padded_layout)) {
            continue;
        }
        node.set_output_padding(padding{}, port);

        // Dense users legalize their own inputs; the others keep reading the padded layout the padding passes planned.
        const std::vector<program_node*> users(node.get_users().begin(), node.get_users().end());
        for (auto* usr : users) {
            if (usr->requires_dense_io()) {
                continue;
            }
            for (size_t i = 0; i < usr->get_dependencies().size(); i++) {
                const auto [dep, dep_port] = usr->get_dependency_with_port(i);
                if (dep != &node || static_cast<size_t>(dep_port) != port) {
                    continue;
                }
                auto reorder_node = std::make_shared<reorder>(node.id() + "_out" + std::to_string(port) + "_pad_reorder_" + usr->id() + "_in" + std::to_string(i),
                                                              input_info(node.id(), port),
                                                              padded_layout);
                auto& new_reorder = p.get_or_create(reorder_node);
                p.add_intermediate(new_reorder, *usr, i);
                new_reorder.recalc_output_layouts(false);
            }
        }
    }
}

}  // namespace

void legalize_dense_io::run(program& p) {
    auto itr = p.get_processing_order().begin();
    while (itr != p.get_processing_order().end()) {
        auto* node = *itr++;
        if (!node->requires_dense_io()) {
            continue;
        }
        legalize_inputs(p, *node);
        legalize_outputs(p, *node);
    }
}

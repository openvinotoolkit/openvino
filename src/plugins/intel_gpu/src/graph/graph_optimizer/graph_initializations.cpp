// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pass_manager.h"
#include "program_node.h"

#include <algorithm>
#include <cctype>
#include <iomanip>
#include <string>
#include <vector>
#include <memory>
#include <utility>
#include <map>

using namespace cldnn;

namespace cldnn {

void graph_initializations::set_outputs(program& p) {
    auto custom_outputs = p.get_config().get_custom_outputs();
    p._output_endpoints.clear();
    if (!custom_outputs.empty()) {
        for (auto const& output : custom_outputs) {
            // UIA-3a-i: "<node id>.<port>" selects an output port of a multi-output node, unless the whole string is a node id.
            primitive_id target_id = output;
            size_t port = 0;
            if (!p.has_node(output)) {
                const auto dot = output.rfind('.');
                const bool digits = dot != std::string::npos && dot + 1 < output.size() &&
                                    std::all_of(output.begin() + dot + 1, output.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
                if (digits) {
                    target_id = output.substr(0, dot);
                    port = std::stoul(output.substr(dot + 1));
                }
            }
            OPENVINO_ASSERT(p.has_node(target_id), "not found custom output node in current cldnn::program: ", output);
            auto o_node = p.get_node_ptr(target_id);
            OPENVINO_ASSERT(port < std::max<size_t>(o_node->get_outputs_count(), 1), "custom output port ", port, " is out of range for node ", target_id);
            o_node->set_output_port(port, true);
            if (std::find(p.outputs.begin(), p.outputs.end(), o_node.get()) == p.outputs.end()) {
                p.outputs.push_back(o_node.get());
            }
            p._output_endpoints.push_back({output, target_id, static_cast<uint16_t>(port)});
        }
    } else {
        for (auto& node : p.nodes_map) {
            if (node.second->is_endpoint() && !node.second->is_type<data>()) {
                node.second->set_output(true);
                p.outputs.push_back(node.second.get());
                p._output_endpoints.push_back({node.second->id(), node.second->id(), 0});
            }
        }
    }
}

void graph_initializations::run(program& p) {
    set_outputs(p);

    auto forcing_map = p.get_config().get_force_implementations();
    std::vector<primitive_id> missing_forced_nodes;
    for (auto& kv : forcing_map) {
        if (p.has_node(kv.first)) {
            p.get_node(kv.first).set_forced_impl_type(kv.second.impl_type);
        } else {
            missing_forced_nodes.push_back(kv.first);
        }
    }

    if (!missing_forced_nodes.empty() && !p.is_internal_program()) {
        std::string missing_ids;
        for (size_t i = 0; i < missing_forced_nodes.size(); ++i) {
            missing_ids += missing_forced_nodes[i];
            if (i + 1 < missing_forced_nodes.size()) {
                missing_ids += ", ";
            }
        }

        OPENVINO_THROW("[GPU] force_implementations contains primitive ids that are not present in graph: ", missing_ids);
    }

    p.get_processing_order().calc_processing_order(p);
}
}  // namespace cldnn

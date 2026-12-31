// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <exception>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/mutable_data.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "pass_manager.h"
#include "program_node.h"
#include "registry/implementation_manager.hpp"
#include "registry/registry.hpp"

using namespace cldnn;

void compile_graph::run(program& p) {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, "pass::CompileGraph");
    const auto& forcing_map = p.get_config().get_force_implementations();

    for (const auto& node : p.get_processing_order()) {
        node->set_unique_id();
        if (!node->is_type<data>()) {
            node->get_output_layout();
        }
    }

    auto task_executor = p.get_task_executor();
    auto& proc_order = p.get_processing_order();
    std::vector<ov::threading::Task> tasks;
    std::exception_ptr exception;
    std::mutex exception_mutex;
    // The tasks read the selected implementations of other nodes (program_node::need_lockable_memory), so the new ones
    // are set only when all the tasks are done.
    std::vector<std::pair<program_node*, std::unique_ptr<primitive_impl>>> selected_impls;
    selected_impls.reserve(proc_order.size());

    for (const auto& node : proc_order) {
        bool can_select_impl = !node->is_type<data>() && (!node->is_type<mutable_data>() || !node->get_dependencies().empty());

        if (can_select_impl) {
            auto& selected_impl = selected_impls.emplace_back(node, nullptr).second;
            tasks.emplace_back([node, &selected_impl, &forcing_map, &exception, &exception_mutex] {
                try {
                    const auto& params = node->get_kernel_impl_params();
                    auto shape_type = ImplementationManager::get_shape_type(*params);
                    const bool has_forced_impl = forcing_map.find(node->id()) != forcing_map.end();
                    auto selected_impl_manager = node->type()->choose_impl(*node, shape_type);
                    std::string fail_reason;
                    try {
                        if (selected_impl_manager) {
                            selected_impl = selected_impl_manager->create(*node, *params);
                        }
                    } catch (std::exception& e) {
                        fail_reason = e.what();
                    }

                    OPENVINO_ASSERT(shape_type == shape_types::dynamic_shape || selected_impl != nullptr,
                                    "[GPU] Failed to select implementation for"
                                    "\nname:",
                                    node->id(),
                                    "\ntype: ",
                                    node->get_primitive()->type_string(),
                                    "\noriginal_type: ",
                                    node->get_primitive()->origin_op_type_name,
                                    " ",
                                    fail_reason);

                    OPENVINO_ASSERT(!has_forced_impl || selected_impl != nullptr || shape_type == shape_types::dynamic_shape,
                                    "[GPU] force_implementations requested for primitive but no implementation was selected"
                                    "\nname: ",
                                    node->id(),
                                    "\nforced impl_type: ",
                                    forcing_map.at(node->id()).impl_type,
                                    "\nforced kernel_name: ",
                                    forcing_map.at(node->id()).kernel_name,
                                    "\nforced output_format: ",
                                    forcing_map.at(node->id()).output_format,
                                    "\n",
                                    fail_reason);
                } catch (std::exception&) {
                    std::lock_guard<std::mutex> lock(exception_mutex);
                    exception = std::current_exception();
                }
            });
        }
    }

    task_executor->run_and_wait(tasks);
    tasks.clear();

    if (exception) {
        std::rethrow_exception(exception);
    }

    for (auto& [node, selected_impl] : selected_impls) {
        node->set_selected_impl(std::move(selected_impl));
    }
}

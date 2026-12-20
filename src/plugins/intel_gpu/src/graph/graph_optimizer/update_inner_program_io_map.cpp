// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <iterator>
#include <list>
#include <memory>
#include <utility>
#include <vector>

#include "condition_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/condition.hpp"
#include "intel_gpu/primitives/loop.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "loop_inst.h"
#include "pass_manager.h"
#include "program_helpers.h"
#include "program_node.h"

using namespace cldnn;

void update_inner_program_io_map::run(program& p) {
    for (const auto& node : p.get_processing_order()) {
        if (node->is_type<loop>()) {
            loop_node& node2 = node->as<loop>();
            for (const auto& info : p.get_optimized()) {
                if (info.second.size() != 1) {
                    continue;
                }
                const primitive_id& old_primitive_id = info.first;
                const primitive_id& new_primitive_id = info.second.front();
                node2.update_primitive_map(old_primitive_id, new_primitive_id);
                node2.update_primitive_map(old_primitive_id, new_primitive_id, false); // update internal id
            }
        } else if (node->is_type<condition>()) {
            condition_node& cond = node->as<condition>();
            for (const auto& info : p.get_optimized()) {
                if (info.second.size() != 1) {
                    continue;
                }
                const primitive_id& old_primitive_id = info.first;
                const primitive_id& new_primitive_id = info.second.front();
                cond.update_primitive_map(old_primitive_id, new_primitive_id);
            }
        }
    }
}

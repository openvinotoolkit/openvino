// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "graph/include/primitive_inst.h"

namespace cldnn {
// This class is intended to allow using private methods from primitive_inst within tests_core_internal project.
// Once needed, more methods wrapper should be added here.
class PrimitiveInstTestHelper {
public:
    static void set_allocation_done_by_other(const std::shared_ptr<primitive_inst>& inst, bool val) {
        inst->_allocation_done_by_other = val;
    }
    static void set_update_shape_done_by_other(const std::shared_ptr<primitive_inst>& inst, bool val) {
        inst->_update_shape_done_by_other = val;
    }
    static bool get_update_shape_done_by_other(const std::shared_ptr<primitive_inst>& inst) {
        return inst->_update_shape_done_by_other;
    }
    static bool get_allocation_done_by_other(const std::shared_ptr<primitive_inst>& inst) {
        return inst->_allocation_done_by_other;
    }
    static void do_runtime_in_place_crop(const std::shared_ptr<primitive_inst>& inst) {
        inst->do_runtime_in_place_crop();
    }
    static void set_node(const std::shared_ptr<primitive_inst>& inst, const program_node* node) {
        inst->_node = node;
    }
    static bool need_reset_output_memory(const std::shared_ptr<primitive_inst>& inst) {
        return inst->need_reset_output_memory();
    }
    static void update_weights(const std::shared_ptr<primitive_inst>& inst) {
        inst->update_weights();
    }
    static void cache_original_weights(const std::shared_ptr<primitive_inst>& inst) {
        const auto weights_idx = inst->get_node().get_primitive()->input.size();
        const auto original_weights = inst->dep_memory_ptr(weights_idx);
        inst->_reordered_weights_cache.add(original_weights->get_layout(), original_weights);
    }
    static void cache_weights(const std::shared_ptr<primitive_inst>& inst, const memory::ptr& weights) {
        inst->_reordered_weights_cache.add(weights->get_layout(), weights);
    }
    static memory::ptr get_cached_weights(const std::shared_ptr<primitive_inst>& inst, const layout& weights_layout) {
        return inst->_reordered_weights_cache.get(weights_layout);
    }
    static bool is_value_purely_from_shapes(const std::shared_ptr<primitive_inst>& inst) {
        return inst->_value_purely_from_shapes;
    }
    static bool can_cache_output_layouts(const primitive_inst& inst) {
        return inst._can_cache_output_layouts;
    }
    static bool can_cache_output_layouts(const std::shared_ptr<primitive_inst>& inst) {
        return inst->_can_cache_output_layouts;
    }
    static bool can_memoize_shape_subgraph(const std::shared_ptr<primitive_inst>& inst) {
        return inst->_can_memoize_shape_subgraph;
    }
    static size_t num_output_layout_shape_roots(const primitive_inst& inst) {
        return inst._num_output_layout_shape_roots;
    }
    static size_t num_output_layout_shape_roots(const std::shared_ptr<primitive_inst>& inst) {
        return inst->_num_output_layout_shape_roots;
    }
    static uint64_t get_shape_memo_hit_count(const primitive_inst& inst) {
        return inst._shape_memo_hit_count;
    }
    static uint64_t get_shape_memo_hit_count(const std::shared_ptr<primitive_inst>& inst) {
        return inst->_shape_memo_hit_count;
    }
};
}  // namespace cldnn

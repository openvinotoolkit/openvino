// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "primitive_inst.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include "activation_inst.h"
#include "arg_max_min_inst.h"
#include "assign_inst.h"
#include "broadcast_inst.h"
#include "condition_inst.h"
#include "convolution_inst.h"
#include "crop_inst.h"
#include "data_inst.h"
#include "deconvolution_inst.h"
#include "dynamic_quantize_inst.h"
#include "eltwise_inst.h"
#include "experimental_detectron_roi_feature_extractor_inst.hpp"
#include "fully_connected_inst.h"
#include "gather_inst.h"
#include "gemm_inst.h"
#include "graph_optimizer/prepare_buffer_fusing.h"
#include "input_layout_inst.h"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/serialization/set_serializer.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/multi_tensor_variable_state.hpp"
#include "intel_gpu/plugin/sync_infer_request.hpp"
#include "intel_gpu/primitives/implementation_desc.hpp"
#include "intel_gpu/runtime/compilation_context.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/stream.hpp"
#include "intel_gpu/runtime/tensor_accessor.hpp"
#include "json_object.h"
#include "kv_cache_inst.h"
#include "loop_inst.h"
#include "lora_inst.h"
#include "mutable_data_inst.h"
#include "non_max_suppression_inst.h"
#include "ov_ops/dynamic_quantize.hpp"
#include "paged_attention_inst.h"
#include "permute_inst.h"
#include "pooling_inst.h"
#include "program_helpers.h"
#include "quantize_inst.h"
#include "range_inst.h"
#include "read_value_inst.h"
#include "reduce_inst.h"
#include "registry/implementation_manager.hpp"
#include "registry/registry.hpp"
#include "reorder_inst.h"
#include "resample_inst.h"
#include "reshape_inst.h"
#include "rms_inst.h"
#include "scatter_elements_update_inst.h"
#include "scatter_nd_update_inst.h"
#include "scatter_update_inst.h"
#include "select_inst.h"
#include "shape_of_inst.h"
#include "slice_inst.h"
#include "softmax_inst.h"
#include "stateless_kv_inst.h"
#include "strided_slice_inst.h"
#include "swiglu_inst.h"
#include "tile_inst.h"
#include "utils.hpp"

#ifdef ENABLE_ONEDNN_FOR_GPU
#    include <impls/onednn/utils.hpp>
#endif

namespace cldnn {
namespace {

bool requires_imad_isv4_padding_initialization(const layout& weights_layout) {
    return (weights_layout.format == format::os_is_yx_osv16_isv4 ||
            weights_layout.format == format::g_os_is_yx_osv16_isv4) &&
           weights_layout.feature() % 4 != 0;
}

template <typename T>
bool is_optimized_output_user(const T user) {
    if (user->can_be_optimized()) {
        if (user->is_output()) {
            return true;
        }

        auto users = user->get_users();
        return std::any_of(users.begin(), users.end(), [](const auto& u) {
            return is_optimized_output_user(u);
        });
    }
    return false;
}
bool is_output_buffer(const primitive_inst* prim, bool runtime_alloc) {
    if (prim->is_output()) {
        return true;
    }

    // Try to recursively find any optimized out user which is also network output
    if (runtime_alloc) {
        // Try to recursively find any optimized out user which is also network output
        for (const auto& user : prim->get_user_insts()) {
            if (is_optimized_output_user<const primitive_inst*>(user)) {
                return true;
            }
        }
    } else {
        for (const auto& user : prim->get_node().get_users()) {
            if (is_optimized_output_user<const program_node*>(user)) {
                return true;
            }
        }
    }
    return false;
}

bool is_user_cpu(const program_node* user) {
    if (user->can_be_optimized() || (user->is_type<crop>() && user->as<crop>().can_runtime_contiguous_subbuffer())) {
        auto users = user->get_users();
        for (const auto& u : users) {
            if (is_user_cpu(u)) {
                return true;
            }
        }
    }
    bool is_cpu = user->get_selected_impl() ? user->get_selected_impl()->is_cpu() : user->get_preferred_impl_type() == impl_types::cpu;
    return is_cpu;
}

bool has_cpu_user_not_shape_of(const program_node* user) {
    if (user->can_be_optimized() || (user->is_type<crop>() && user->as<crop>().can_runtime_contiguous_subbuffer())) {
        auto users = user->get_users();
        return std::any_of(users.begin(), users.end(), [](const auto& u) {
            return has_cpu_user_not_shape_of(u);
        });
    }
    if (auto* impl = user->get_selected_impl()) {
        // Use requires_lockable_input() rather than is_cpu() directly. Some impls
        // are registered as CPU but do not actually access their inputs from the
        // host (e.g. assign, which only enqueues USM memcpy). Those impls opt out
        // of forcing their producer into lockable memory.
        return impl->requires_lockable_input() && !user->is_type<shape_of>();
    }
    return false;
}

bool has_any_cpu_user_not_shape_of(const std::list<const program_node*>& users) {
    return std::any_of(users.begin(), users.end(), [](const auto& user) {
        return has_cpu_user_not_shape_of(user);
    });
}

primitive_id tag_port_number(const primitive_id& in, size_t port = 0) {
    return in + ".port" + std::to_string(port);
}
}  // namespace

bool is_any_user_cpu(const std::list<const program_node*>& users) {
    return std::any_of(users.begin(), users.end(), [](const auto& user) {
        return is_user_cpu(user);
    });
}

static bool has_non_constant_weights(const program_node& node) {
    const bool weightable = node.is_type<fully_connected>() || node.is_type<convolution>() || node.is_type<deconvolution>();
    return weightable && !node.get_dependency(node.get_primitive()->input.size()).is_constant();
}

static memory::ptr get_memory_from_pool(engine& _engine,
                                        uint32_t net_id,
                                        memory_pool& pool,
                                        const program_node& _node,
                                        const layout& layout,
                                        allocation_type type,
                                        bool reusable_across_network,
                                        const memory_restricter<uint32_t>& memory_dependencies,
                                        bool reset = true,
                                        memory* curr_memory = nullptr) {
    OPENVINO_ASSERT(!layout.is_dynamic() || layout.has_upper_bound(), "[GPU] Can't allocate output for dynamic layout without upper bound");
    // Use layout with max tensor for dynamic shape with upper bound
    if (_node.get_program().get_config().get_enable_memory_pool()) {
        if (curr_memory != nullptr) {
            pool.release_memory(curr_memory, _node.get_unique_id(), _node.id(), net_id);
        }
        return pool
            .get_memory(layout, _node.id(), _node.get_unique_id(), net_id, memory_dependencies, type, reusable_across_network, reset, _node.is_dynamic());
    }
    return pool.get_memory(layout, type, reset);
}

std::shared_ptr<kernel_impl_params> primitive_impl::get_weights_reorder_kernel_params() const {
    if (!need_weights_reorder()) {
        return nullptr;
    }

    auto reorder_kernel_params = std::make_shared<kernel_impl_params>();
    auto prim = std::make_shared<reorder>("", input_info(), _weights_reorder_params);
    reorder_kernel_params->desc = prim;
    reorder_kernel_params->unique_id = _weights_reorder_params->hash();
    reorder_kernel_params->input_layouts.push_back(_weights_reorder_params->get_input_layout());
    reorder_kernel_params->output_layouts.push_back(_weights_reorder_params->get_output_layout());
    return reorder_kernel_params;
}

kernel_impl_params primitive_impl::static_canonicalize_shapes(const kernel_impl_params& impl_params) {
    auto updated_impl_params = canonicalize_fused_shapes(impl_params);

    for (auto& input_layout : updated_impl_params.input_layouts) {
        input_layout.set_partial_shape(extend_shape_to_rank_from_end(input_layout.get_partial_shape()));
    }

    for (auto& output_layout : updated_impl_params.output_layouts) {
        output_layout.set_partial_shape(extend_shape_to_rank_from_end(output_layout.get_partial_shape()));
    }

    return updated_impl_params;
}

uint32_t primitive_inst::get_network_id() const {
    return get_network().get_id();
}

void primitive_inst::check_memory_compatibility(const memory& mem, const layout& l) const {
    // The layout with empty tensor (scalar) is regarded as 1 dimension with value 1
    bool single_value_layout = false;
    if (!l.is_dynamic()) {
        const auto& layout_ps = l.get_partial_shape();
        single_value_layout = (layout_ps.size() == 1 && layout_ps[0] == 1);
    }

    const auto& mem_layout = mem.get_layout();
    OPENVINO_ASSERT((mem_layout == l) || l.is_dynamic() || (mem_layout.get_partial_shape().size() == 0 && single_value_layout),
                    "[GPU] Unexpected layout of input memory for ",
                    id(),
                    " node!\n",
                    "Node layout: ",
                    l.to_short_string(),
                    "\n",
                    "Memory layout: ",
                    mem_layout.to_short_string());

    // check shared image/buffer compatibility, if applicable
    auto params = mem.get_internal_params();
    if (params.mem_type != shared_mem_type::shared_mem_empty) {
        auto& net_engine = get_network().get_engine();
        auto& mem_engine = *mem.get_engine();
        OPENVINO_ASSERT(mem.is_allocated_by(net_engine),
                        "[GPU] Can't set memory due to engines mismatch. ",
                        "Network was created for ",
                        &net_engine,
                        " (",
                        net_engine.get_device_info().dev_name,
                        ") engine",
                        " while memory object was allocated for ",
                        &mem_engine,
                        " (",
                        mem_engine.get_device_info().dev_name,
                        ")");

        switch (params.mem_type) {
        case shared_mem_type::shared_mem_vasurface:
        case shared_mem_type::shared_mem_image:
            OPENVINO_ASSERT(l.format.is_image_2d(), "Attempt to set user-supplied input or output image instead of a buffer");
            break;
        case shared_mem_type::shared_mem_buffer:
        case shared_mem_type::shared_mem_dxbuffer:
            OPENVINO_ASSERT(!l.format.is_image_2d(), "Attempt to set user-supplied input or output buffer instead of an image");
            break;
        case shared_mem_type::shared_mem_usm:
            break;
        default:
            OPENVINO_THROW("Attempt to set user-supplied input or output memory of unknown/invalid type");
            break;
        }
    }
}

event::ptr primitive_inst::set_output_memory(memory::ptr mem_new, bool check, size_t idx) {
    auto& eng = get_network().get_engine();
    // A dynamic output bound at the same pointer may still change capacity, e.g. a smaller caller view.
    const auto same_capacity = [&]() {
        const auto& new_layout = mem_new->get_layout();
        return new_layout.data_type == _outputs[idx]->get_layout().data_type && new_layout.get_linear_size() == _max_output_layout_count[idx];
    };
    // skip all the buzz if no action actually required
    event::ptr ev = nullptr;
    if (_outputs[idx] && eng.is_the_same_buffer(*mem_new, *_outputs[idx]) && (!is_dynamic() || same_capacity())) {
        // The remote permute alias is stored only for the primary output owned by this primitive.
        if (idx == 0) {
            _remote_permute_output_alias.reset();
        }
        return nullptr;
    }

    const auto& ol = _impl_params->get_output_layout(idx);

    if (check) {
        check_memory_compatibility(*mem_new, ol);
    }

    if (is_constant()) {
        ev = mem_new->copy_from(get_network().get_stream(), *_outputs[idx], false);
    } else {
        clear_realloc_outputs_lru();
        _outputs[idx] = mem_new;
        _max_output_layout_count[idx] = mem_new->get_layout().get_linear_size();
        // Refresh dynamic arguments during preparation even if the input shape is unchanged.
        if (is_dynamic()) {
            set_flag(ExecutionFlags::MEMORY_CHANGED);
        }
        // Replacing the primary output means any borrowed remote permute view is no longer active.
        if (idx == 0) {
            _remote_permute_output_alias.reset();
        }
    }
    return ev;
}

void primitive_inst::collect_and_sync_shape_infer_memory_deps() {
    auto queue_type = get_network().get_stream().get_queue_type();
    auto memory_deps = _can_cache_output_layouts ? _const_memory_deps : get_node().get_const_memory_deps();
    std::vector<event::ptr> dependencies_events;
    bool has_runtime_deps = false;
    bool need_queue_finish = false;
    const bool is_slice_node = get_node().is_type<slice>();
    for (const auto& i : _shape_infer_deps) {
        if (is_slice_node && i == 0) {
            continue;
        }
        // Some primitives may have flexible count of deps (e.g. reshape), thus allow skipping some deps
        if (memory_deps.count(i) > 0 || i >= get_node().get_dependencies().size() || i >= _deps.size()) {
            continue;
        }

        auto& dep = _deps[i].first;
        auto& dep_port = _deps[i].second;
        // exclude fused node from memory_deps
        if (get_node().is_fused_dep(i)) {
            break;
        }

        auto dep_mem = dep->output_memory_ptr(dep_port);
        memory_deps.insert({i, dep_mem});

        // Ignore shape infer dependency for input_layout when processing paged_attention nodes
        if (get_node().is_type<paged_attention>() && dep->get_node().is_type<input_layout>()) {
            continue;
        }

        if (!get_node().is_type<shape_of>() && !(dep->get_node().get_selected_impl() ? dep->get_node().get_selected_impl()->is_cpu()
                                                                                     : dep->get_node().get_preferred_impl_type() == impl_types::cpu)) {
            has_runtime_deps = true;

            if (dep->get_impl_params()->out_event) {
                dependencies_events.push_back(dep->get_impl_params()->out_event);

                GPU_DEBUG_TRACE_DETAIL << id() << ": shape infer will wait event for dependency " << i << "\n";
            } else if (queue_type != QueueTypes::out_of_order) {
                need_queue_finish = true;
                GPU_DEBUG_TRACE_DETAIL << id() << ": shape infer will finish queue for dependency " << i << "\n";
            }
        }
    }

    if (has_runtime_deps) {
        OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("update_shape_sync: " + id()));
        GPU_DEBUG_TRACE_DETAIL << "runtime synchronization(" << (need_queue_finish ? "finish" : "event") << ") for " << id() << " shape inference\n";
        if (!need_queue_finish) {
            get_network().get_stream().wait_for_events(dependencies_events);
        } else {
            get_network().get_stream().finish();
        }
    }

    _impl_params->memory_deps = std::move(memory_deps);
}

void primitive_inst::update_shape() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("update_shape: " + id()));
    GPU_DEBUG_PROFILED_STAGE(instrumentation::pipeline_stage::shape_inference);
    if (_update_shape_done_by_other) {
        _update_shape_done_by_other = false;  // reset
        GPU_DEBUG_TRACE_DETAIL << id() << ": update shape is done by other: " << _impl_params->output_layouts[0].to_short_string() << std::endl;
        return;
    }
    bool input_shape_changed = false;
    if (can_use_dynamic_dep_layouts(_impl_params->input_layouts)) {
        for (const size_t i : _dynamic_dep_indices) {
            const auto idx = _deps[i].second;
            const auto& new_shape = _deps[i].first->_impl_params->get_output_layout(idx);
            if (!fast_layout_equal(_impl_params->get_input_layout(i), new_shape)) {
                GPU_DEBUG_TRACE_DETAIL << id() << ": update shape dep [" << i << "] : " << _deps[i].first->id()
                                       << " was: " << _impl_params->get_input_layout(i).to_short_string()
                                       << " now: " << new_shape.to_short_string() << std::endl;
                _impl_params->input_layouts[i] = new_shape;
                input_shape_changed = true;
            }
        }
    } else {
        for (size_t i = 0; i < _deps.size(); i++) {
            auto idx = _deps[i].second;
            const auto& new_shape = _deps[i].first->_impl_params->get_output_layout(idx);
            if (!fast_layout_equal(_impl_params->get_input_layout(i), new_shape)) {
                GPU_DEBUG_TRACE_DETAIL << id() << ": update shape dep [" << i << "] : " << _deps[i].first->id()
                                       << " was: " << _impl_params->get_input_layout(i).to_short_string()
                                       << " now: " << new_shape.to_short_string() << std::endl;
                _impl_params->input_layouts[i] = new_shape;
                input_shape_changed = true;
            }
        }
    }
    // Shape inference and impl selection of convolution / deconvolution use weights_layout. It is taken from the node,
    // so for runtime weights with a dynamic shape it must follow the actual weights input
    if (_impl_params->weights_layout.has_value() && (get_node().is_type<convolution>() || get_node().is_type<deconvolution>())) {
        const auto weights_idx = get_node().get_primitive()->input.size();
        const auto& weights_pshape = _impl_params->get_input_layout(weights_idx).get_partial_shape();
        if (_impl_params->weights_layout->get_partial_shape() != weights_pshape) {
            _impl_params->weights_layout = _impl_params->weights_layout->clone_with_other_shape(weights_pshape);
        }
    }
    if (get_node().is_type<read_value>()) {
        auto prim = get_node().as<read_value>().get_primitive();
        const auto& variable_id = prim->variable_id;
        auto& variable = get_network().get_variable(variable_id);

        auto update_state_layout = [&](ov::intel_gpu::VariableStateBase& variable, layout new_layout, size_t layout_idx) {
            // If variable is not set and we have an initializer - use it's shape as shape of variable
            if (!variable.is_set() && _impl_params->input_layouts.size() > layout_idx) {
                new_layout = _impl_params->get_input_layout(layout_idx);
            }

            // If we still have a dynamic dimension, which basiclly means that we don't have an initializer, then replace dynamic dims with 0
            if (new_layout.is_dynamic()) {
                auto pshape = new_layout.get_partial_shape();
                for (auto& d : pshape) {
                    if (d.is_dynamic()) {
                        d = 0;
                    }
                }
                new_layout.set_partial_shape(pshape);
            }

            variable.set_layout(new_layout);

            if (_impl_params->state_layouts[layout_idx] != new_layout) {
                _impl_params->state_layouts[layout_idx] = new_layout;
                GPU_DEBUG_TRACE_DETAIL << "Update " << layout_idx << " layout: " << new_layout.to_short_string() << "\n";
                input_shape_changed = true;
            }
        };

        if (_impl_params->state_layouts.empty()) {
            _impl_params->state_layouts.resize(1);
        }

        // Initial variable shape is taken from variable itself
        auto new_layout = variable.get_layout();
        update_state_layout(variable, new_layout, 0);

        if (prim->num_outputs > 1) {
            if (auto* compressed_cache_variable = dynamic_cast<ov::intel_gpu::VariableStateIndirectKVCacheCompressed*>(&variable)) {
                _impl_params->state_layouts.resize(compressed_cache_variable->has_zp_state() ? 3 : 2);

                auto scales_state = compressed_cache_variable->get_compression_scale_state();
                auto new_scales_layout = scales_state->get_layout();
                update_state_layout(*scales_state, new_scales_layout, 1);

                if (compressed_cache_variable->has_zp_state()) {
                    auto zp_state = compressed_cache_variable->get_compression_zp_state();
                    auto new_zp_layout = zp_state->get_layout();
                    update_state_layout(*zp_state, new_zp_layout, 2);
                }
            }
        }
    }

    // Unlike shape_of, this root's dependencies are ordinary data-typed scalars whose layout never
    // changes between iterations (only their value does), so the layout diff above can never observe
    // a change here. Treat every run as changed: it is the only safe signal available, and this node
    // is a cheap scalar computation, so always recomputing it is not a meaningful perf concern.
    if (get_node().get_primitive()->is_shape_of_subgraph_root) {
        input_shape_changed = true;
    }

    set_flag(ExecutionFlags::SHAPE_CHANGED, input_shape_changed);

    // We assume that tensor ranks are static, thus shape_of doesn't need to update anything even if input shape is dynamic
    if (get_node().is_type<shape_of>() && !input_shape_changed) {
        return;
    }

    // if input shape is not changed, loop doesn't need to update anything.
    // because actual output layout will be calculated after the end of body network execution.
    if (get_node().is_type<loop>() && !input_shape_changed) {
        return;
    }

    // Do not update shapes in shape_of subraph if shape_of's input shape is not changed
    if (get_node().is_in_shape_of_subgraph()) {
        bool subgraph_input_changed = false;
        for (size_t i = 0; i < _dependant_shape_of_insts.size(); i++) {
            if (_dependant_shape_of_insts[i]->get_flag(ExecutionFlags::SHAPE_CHANGED)) {
                subgraph_input_changed = true;
                break;
            }
        }

        if (!subgraph_input_changed) {
            GPU_DEBUG_TRACE_DETAIL << id() << ": skip shape_update, because it is in shape_of_subgraph and input shape is not changed\n";
            unset_flag(ExecutionFlags::SHAPE_CHANGED);
            return;
        }

        // If the input shape of root ShapeOf node has changed, update node's parameters as well.
        set_flag(ExecutionFlags::SHAPE_CHANGED, subgraph_input_changed);
    }

    // Even though the predecessors' shapes are not changed, the output shape might be updated by the mem_dep
    if (!_can_cache_output_layouts) {
        for (const auto& i : _shape_infer_deps) {
            if (i < get_node().get_dependencies().size() && !get_node().is_fused_dep(i) && get_node().get_dependency(i).is_type<data>()) {
                continue;
            }
            if (i >= _deps.size()) {
                continue;
            }

            if (_deps[i].first->get_node().is_in_shape_of_subgraph() &&
                (_deps[i].first->get_node().get_selected_impl() ? _deps[i].first->get_node().get_selected_impl()->is_cpu()
                                                                : _deps[i].first->get_node().get_preferred_impl_type() == impl_types::cpu)) {
                bool can_skip = true;
                const auto& insts = _deps[i].first->_dependant_shape_of_insts;
                for (const auto& inst : insts) {
                    can_skip &= !inst->get_flag(ExecutionFlags::SHAPE_CHANGED);
                }
                if (can_skip) {
                    continue;
                }
            }

            input_shape_changed = true;
        }
    } else if (_num_output_layout_shape_roots > 0) {
        if (_active_output_layouts_slot < 0 || !_output_layouts_lru[static_cast<size_t>(_active_output_layouts_slot)].valid) {
            input_shape_changed = true;
        } else {
            const auto& active_entry = _output_layouts_lru[static_cast<size_t>(_active_output_layouts_slot)];
            for (size_t r = 0; r < _num_output_layout_shape_roots; ++r) {
                if (!fast_layout_equal(active_entry.root_layouts[r], _output_layout_shape_roots[r]->get_shape_root_input_layout())) {
                    input_shape_changed = true;
                    break;
                }
            }
        }
    }

    if (!get_node().is_type<kv_cache>() && !get_node().is_type<stateless_kv>() &&
        (!get_node().is_type<strided_slice>() || (_can_cache_output_layouts && _active_output_layouts_slot >= 0)) &&
        !input_shape_changed && _impl_params->get_output_layout().is_static()) {
        if (get_node().is_type<assign>()) {
            // A reset restores the initial layout of the variable even when the assigned shape does not change.
            get_network().get_variable(get_node().as<assign>().get_primitive()->variable_id).set_layout(_impl_params->get_output_layout());
        }
        return;
    }

    auto queue_type = get_network().get_stream().get_queue_type();
    std::vector<layout> computed_layouts;
    const std::vector<layout>* layouts_ptr = nullptr;
    if (_can_cache_output_layouts) {
        const bool use_dyn_deps = can_use_dynamic_dep_layouts(_impl_params->input_layouts);
        bool cache_hit = false;
        for (size_t s = 0; s < kOutputLayoutsLruCapacity; ++s) {
            auto& entry = _output_layouts_lru[s];
            if (!entry.valid || entry.indexed_inputs != use_dyn_deps || entry.num_root_layouts != _num_output_layout_shape_roots) {
                continue;
            }
            const bool match = use_dyn_deps
                                   ? fast_indexed_layouts_equal(entry.input_layouts, _impl_params->input_layouts, _dynamic_dep_indices)
                                   : fast_layouts_equal(entry.input_layouts, _impl_params->input_layouts);
            if (!match) {
                continue;
            }
            bool roots_match = true;
            for (size_t r = 0; r < _num_output_layout_shape_roots; ++r) {
                if (!fast_layout_equal(entry.root_layouts[r], _output_layout_shape_roots[r]->get_shape_root_input_layout())) {
                    roots_match = false;
                    break;
                }
            }
            if (!roots_match) {
                continue;
            }
            entry.lru_tick = ++_output_layouts_lru_clock;
            _active_output_layouts_slot = static_cast<int32_t>(s);
            if (!entry.input_offsets.empty()) {
                _impl_params->input_offsets = entry.input_offsets;
            }
            layouts_ptr = &entry.raw_output_layouts;
            cache_hit = true;
            break;
        }
        if (!cache_hit) {
            if (_all_shape_infer_deps_const) {
                if (_impl_params->memory_deps.size() != _const_memory_deps.size()) {
                    _impl_params->memory_deps = _const_memory_deps;
                }
            } else {
                collect_and_sync_shape_infer_memory_deps();
            }
            size_t target_idx = 0;
            uint64_t min_tick = UINT64_MAX;
            for (size_t s = 0; s < kOutputLayoutsLruCapacity; ++s) {
                if (!_output_layouts_lru[s].valid) {
                    target_idx = s;
                    break;
                }
                if (_output_layouts_lru[s].lru_tick < min_tick) {
                    min_tick = _output_layouts_lru[s].lru_tick;
                    target_idx = s;
                }
            }
            auto& dst = _output_layouts_lru[target_idx];
            dst.valid = true;
            dst.fusion_validated = false;
            dst.indexed_inputs = use_dyn_deps;
            if (use_dyn_deps) {
                dst.input_layouts.resize(_dynamic_dep_indices.size());
                for (size_t k = 0; k < _dynamic_dep_indices.size(); ++k) {
                    dst.input_layouts[k] = _impl_params->input_layouts[_dynamic_dep_indices[k]];
                }
            } else {
                dst.input_layouts = _impl_params->input_layouts;
            }
            dst.num_root_layouts = _num_output_layout_shape_roots;
            for (size_t r = 0; r < _num_output_layout_shape_roots; ++r) {
                dst.root_layouts[r] = _output_layout_shape_roots[r]->get_shape_root_input_layout();
            }
            dst.raw_output_layouts = get_node().type()->calc_output_layouts(*_node, *_impl_params);
            dst.input_offsets = _impl_params->input_offsets;
            dst.lru_tick = ++_output_layouts_lru_clock;
            _active_output_layouts_slot = static_cast<int32_t>(target_idx);
            layouts_ptr = &dst.raw_output_layouts;
        }
    } else {
        _active_output_layouts_slot = -1;
        collect_and_sync_shape_infer_memory_deps();
        computed_layouts = get_node().type()->calc_output_layouts(*_node, *_impl_params);
        layouts_ptr = &computed_layouts;
    }

    const auto& raw_layouts = *layouts_ptr;
    bool any_output_shape_changed = false;
    for (size_t idx = 0; idx != raw_layouts.size(); ++idx) {
        const auto& raw_layout = raw_layouts[idx];
        const auto& new_pshape = raw_layout.get_partial_shape();
        auto& impl_layout = _impl_params->output_layouts[idx];
        padding target_padding = raw_layout.data_padding;
        if (get_node().is_type<stateless_kv>() && idx == 1) {
            // stateless_kv updates dedicate padding of output[1] in every iteration, don't accumulate.
        } else if (!get_node().is_type<reshape>() || (!get_node().get_input_layout(0).data_padding.is_dynamic() && !get_node().can_be_optimized())) {
            const auto& out_pad = get_node().get_primitive()->get_output_padding(idx);
            target_padding = padding::max(out_pad, padding::max(impl_layout.data_padding, target_padding));
        }

        const bool same_shape = fast_partial_shape_equal(impl_layout.get_partial_shape(), new_pshape);
        if (impl_layout.data_type != raw_layout.data_type ||
            impl_layout.format.value != raw_layout.format.value ||
            !same_shape ||
            impl_layout.data_padding != target_padding) {
            GPU_DEBUG_TRACE_DETAIL << id() << ": update shape: was: " << impl_layout.to_short_string() << " now: " << raw_layout.to_short_string() << std::endl;
            set_flag(ExecutionFlags::SHAPE_CHANGED);
        }

        impl_layout.data_padding = target_padding;
        if (!same_shape) {
            impl_layout.set_partial_shape(new_pshape);
            any_output_shape_changed = true;
        }
        impl_layout.data_type = raw_layout.data_type;
    }

    // Update descriptors of fused operations and set output_layout's shape to all fused ops
    // It's legal as long as fused ops don't change the shape
    if (any_output_shape_changed || !_fusion_shapes_initialized) {
        for (auto& fused_prim : _impl_params->fused_desc) {
            for (size_t i = 0; i < fused_prim.output_layouts.size(); ++i) {
                const auto& target_ps = _impl_params->get_output_layout(i).get_partial_shape();
                if (!fast_partial_shape_equal(fused_prim.output_layouts[i].get_partial_shape(), target_ps)) {
                    fused_prim.output_layouts[i].set_partial_shape(target_ps);
                }
            }
        }
        _fusion_shapes_initialized = true;
    }

    if (get_node().is_type<assign>()) {
        auto desc = get_node().as<assign>().get_primitive();
        get_network().get_variable(desc->variable_id).set_layout(_impl_params->get_output_layout());
    }

    if (get_node().is_type<read_value>()) {
        auto desc = get_node().as<read_value>().get_primitive();
        auto& variable = get_network().get_variable(desc->variable_id);
        // Custom output layout update as update_output_layout handles paddings incorrectly for optimized out read_value + kv_cache pattern
        _impl_params->output_layouts[0] = variable.get_layout();

        if (auto* compressed_cache_variable = dynamic_cast<ov::intel_gpu::VariableStateIndirectKVCacheCompressed*>(&variable)) {
            _impl_params->output_layouts[1] = compressed_cache_variable->get_compression_scale_state()->get_layout();

            if (compressed_cache_variable->has_zp_state()) {
                _impl_params->output_layouts[2] = compressed_cache_variable->get_compression_zp_state()->get_layout();
            }
        }
    }

    if (get_node().is_type<stateless_kv>()) {
        auto& stateless_kv_instance = downcast<stateless_kv_inst>(*this);
        const auto desc = get_node().as<stateless_kv>().get_primitive();
        stateless_kv_instance.set_runtime_state(stateless_kv_inst::compute_runtime_state(*_impl_params, *desc));
    }

    if (get_node().is_type<kv_cache>()) {
        auto& kv_inst = downcast<kv_cache_inst>(*this);
        auto desc = get_node().as<kv_cache>().get_primitive();
        const auto trim_length = kv_cache_inst::compute_trim_length(*_impl_params, *desc);
        if (trim_length > 0) {
            OPENVINO_ASSERT(!desc->indirect && !desc->compressed,
                            "[GPU] Unsupported trim for indirect or compressed kvcache:  indirect:",
                            desc->indirect,
                            "  compressed:",
                            desc->compressed,
                            "  trim:",
                            trim_length);
        }
        kv_inst.set_trim_length(trim_length);

        auto var_mem_size = get_network().get_variable(desc->variable_info.variable_id).get_actual_mem_size();
        // Need to trigger realloc_if_needed
        if (var_mem_size < _impl_params->get_output_layout(0).get_linear_size()) {
            set_flag(ExecutionFlags::SHAPE_CHANGED);
        }
    }

    if (get_node().is_type<dynamic_quantize>() && get_flag(ExecutionFlags::SHAPE_CHANGED)) {
        auto& layout = _impl_params->get_output_layout(0);
        OPENVINO_ASSERT(one_of(layout.data_type, {data_types::f16, data_types::i8, data_types::u8, data_types::f4e2m1, data_types::f8e4m3, data_types::f8e5m2}),
                        "[GPU] Unsupported data type of dynamic_quantize: ",
                        layout.data_type);
        if (layout.data_type == data_types::f16) {
            set_can_be_optimized(true);
        } else {
            set_can_be_optimized(false);
        }
    }

    // required to zero out the number of valid boxes (third output) when NMS is not executed
    if (get_node().is_type<non_max_suppression>()) {
        if (!_impl_params->output_layouts[0].count() && _outputs.size() == 3 && _outputs[2]) {
            const bool out_of_order_queue = queue_type == QueueTypes::out_of_order;
            auto dep_events =
                out_of_order_queue ? std::vector<event::ptr>{get_network().get_stream().enqueue_marker(_impl_params->dep_events)} : std::vector<event::ptr>{};
            add_dep_event(_outputs[2]->fill(get_network().get_stream(), dep_events));
        }
    }
}

kernel_impl_params primitive_inst::get_fake_aligned_params_if_possible(const program_node& node, const kernel_impl_params& orig_impl_param) {
    // disable if fake alignment is not necessary
    if (node.is_output()) {
        GPU_DEBUG_TRACE_DETAIL << " Disable fake alignment : " << node.id() << " is output node" << std::endl;
        return orig_impl_param;
    }

    auto updated_params = get_node().type()->get_fake_aligned_params(orig_impl_param);

    const auto& dev_info = get_node().get_program().get_engine().get_device_info();

    // The target HW of this patch is limited because of performance concern
    if ((dev_info.supports_immad && dev_info.dev_type == device_type::integrated_gpu) || dev_info.gfx_ver.major >= 20) {
        // Check whether the input node has enough space for output data. Otherwise, fake alignment is not possible due to page fault
        // i.e. predecessor node was supposed be increased already
        if (get_node().is_type<fully_connected>() && !dependencies().empty() && dep_memory(0).get_layout().is_static() &&
            fast_static_count(dep_memory(0).get_layout()) < fast_static_count(updated_params.input_layouts[0])) {
            GPU_DEBUG_TRACE_DETAIL << "Roll back fake_aligned params for " << id() << "  allocated: " << dep_memory(0).count()
                                   << "  required: " << updated_params.input_layouts[0].count() << std::endl;
            updated_params = *_impl_params;
        }
    }
    return updated_params;
}

// Check if all dependencies and its predecessors are CPU or constant
static bool check_all_deps_cpu(const primitive_inst* inst) {
    return std::all_of(inst->dependencies().begin(), inst->dependencies().end(), [&](const std::pair<const primitive_inst*, int32_t>& dep) {
        if (dep.first->is_constant() || (dep.first->get_impl() != nullptr && dep.first->get_impl()->is_cpu())) {
            return true;
        }
        // Check if the dependency can be optimized
        if (dep.first->can_be_optimized()) {
            return check_all_deps_cpu(dep.first);
        }
        return false;
    });
}

bool primitive_inst::all_dependencies_cpu_impl() const {
    return check_all_deps_cpu(this);
}

bool primitive_inst::need_reset_output_memory() const {
    if (!_may_need_reset_output_memory) {
        return false;
    }
    for (const auto& user_inst : get_user_insts()) {
        const auto dependency_idx = user_inst->get_node().get_dependency_index(get_node());

        // Check users of optimized_out inst, as the optimized out inst will not be able to
        // reset it's memory
        if (user_inst->can_be_optimized()) {
            // The optimized out user aliases its data input only. Shape infer dependencies (e.g. the target shape of a reshape)
            // are read on host to calculate the output shape, so they must not be reset. The reset is an asynchronous fill which
            // may overwrite the values that a CPU impl (e.g. shape_of) has already written on host.
            const auto& shape_infer_deps = user_inst->_shape_infer_deps;
            if (std::find(shape_infer_deps.begin(), shape_infer_deps.end(), dependency_idx) != shape_infer_deps.end()) {
                continue;
            }
            if (user_inst->need_reset_output_memory()) {
                return true;
            }
            continue;
        }

        if (user_inst->need_reset_input_memory(dependency_idx)) {
            return true;
        }

        // OneDNN requires zero-filled input for padded area
        const bool is_user_onednn_impl = user_inst->get_node().get_preferred_impl_type() == impl_types::onednn;
        const bool is_user_conv = user_inst->get_node().is_type<convolution>();
        if (dependency_idx == 0 && is_user_conv && is_user_onednn_impl) {
            const auto& conv_node = user_inst->get_node().as<convolution>();
            auto& output_layout = _impl_params->get_output_layout(0);
            auto in_channel_count = get_convolution_channel_count(conv_node, output_layout, true);
            // If the channel count is dynamic, we cannot verify feature alignment,
            // so we conservatively do the reset and return true for this condition.
            if (in_channel_count == -1) {
                return true;
            }

            auto get_feature_block_size = [](format fmt) {
                int feature_block_size = 1;
                for (const auto& e : fmt.block_sizes()) {
                    if (e.first == 1) {
                        OPENVINO_ASSERT(feature_block_size == 1, "UNSUPPORTED: multi-blocking for feature axis is not considered");
                        feature_block_size = e.second;
                    }
                }
                return feature_block_size;
            };

            const auto fmt = output_layout.format;
            auto feature_block_size = get_feature_block_size(fmt);
            // if layout is single blocked and feature size is not aligned with the blocking size, need to reset output so that we can guarantee zero-filling
            // NOTE: We may improve this logic to avoid reset if we are sure that it is not "corrupted" by other layers.
            if (in_channel_count % feature_block_size != 0) {
                return true;
            }
        }
    }
    return false;
}

void primitive_inst::clear_output_memory() {
    clear_realloc_outputs_lru();
    _outputs[0] = nullptr;
    _max_output_layout_count[0] = 0;
    _remote_permute_output_alias.reset();
}

void primitive_inst::release_and_clear_output_memory() {
    clear_realloc_outputs_lru();
    if (_mem_allocated && _outputs[0]) {
        get_network().get_memory_pool().release_memory(_outputs[0].get(), get_node().get_unique_id(), id(), get_network_id());
    }
    _mem_allocated = false;
    clear_output_memory();
}

void primitive_inst::realloc_intermediates() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("realloc_intermediates: " + id()));
    GPU_DEBUG_PROFILED_STAGE(instrumentation::pipeline_stage::memory_allocation);
    // intermediate memory allocation is required for primitives consisting of multiple kernels in dynamic case

    const bool has_non_allocated_output = std::any_of(_outputs.begin(), _outputs.end(), [](const auto& output) { return output == nullptr; });
    if (_impl == nullptr || _outputs.empty() || has_non_allocated_output) {
        return;
    }

    if (get_node().is_type<input_layout>()) {
        return;
    }

    const auto& buffer_descs = _impl->get_internal_buffer_descs(*_impl_params);
    if (buffer_descs.empty()) {
        return;
    }

    if (_intermediates_lockable_cache.size() < buffer_descs.size()) {
        _intermediates_lockable_cache.resize(buffer_descs.size());
    }
    if (_intermediates_device_cache.size() < buffer_descs.size()) {
        _intermediates_device_cache.resize(buffer_descs.size());
    }

    auto& engine = get_network().get_engine();
    GPU_DEBUG_CODE(std::string memalloc_info);
    for (size_t i = 0; i < buffer_descs.size(); ++i) {
        const bool need_lockable = buffer_descs[i].m_lockable;
        const auto& target_layout = buffer_descs[i].m_layout;
        auto& entry = need_lockable ? _intermediates_lockable_cache[i] : _intermediates_device_cache[i];

        if (!entry.backing && i < _intermediates_memory.size() && _intermediates_memory[i]) {
            const auto cur_type = _intermediates_memory[i]->get_allocation_type();
            const bool cur_matches_mode = cur_type != allocation_type::unknown &&
                                          ((need_lockable && cur_type != cldnn::allocation_type::usm_device) ||
                                           (!need_lockable && cur_type != cldnn::allocation_type::usm_host));
            if (cur_matches_mode) {
                entry.backing = _intermediates_memory[i];
                entry.reinterpreted = _intermediates_memory[i];
                entry.max_bytes = i < _max_intermediates_memory_sizes.size() ? _max_intermediates_memory_sizes[i] : _intermediates_memory[i]->size();
            }
        }

        const auto cached_type = entry.backing ? entry.backing->get_allocation_type() : allocation_type::unknown;
        const bool can_reuse = cached_type != allocation_type::unknown &&
                               target_layout.bytes_count() <= entry.max_bytes &&
                               ((need_lockable && cached_type != cldnn::allocation_type::usm_device) ||
                                (!need_lockable && cached_type != cldnn::allocation_type::usm_host));

        if (can_reuse) {
            if (!entry.reinterpreted || !fast_layout_equal(entry.reinterpreted->get_layout(), target_layout)) {
                entry.reinterpreted = engine.reinterpret_buffer(*entry.backing, target_layout);
            }
            const memory* prev_mem = (i < _intermediates_memory.size()) ? _intermediates_memory[i].get() : nullptr;
            const bool buffer_changed = (prev_mem == nullptr) || !engine.is_the_same_buffer(*prev_mem, *entry.reinterpreted);
            if (i < _intermediates_memory.size()) {
                _intermediates_memory[i] = entry.reinterpreted;
                _max_intermediates_memory_sizes[i] = entry.max_bytes;
            } else {
                _intermediates_memory.push_back(entry.reinterpreted);
                _max_intermediates_memory_sizes.push_back(entry.max_bytes);
            }
            if (buffer_changed) {
                set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
            }
            GPU_DEBUG_CODE(memalloc_info += ((_intermediates_memory.size() > 1) ? ("i" + to_string(i) + ":") : "") + "reuse_buffer");
        } else {
            // TODO: If there is a kernel which requires reset internal buffer in the future,
            // we'll need additional handle for that purpose like need_reset_output_memory
            const bool need_reset = false;
            auto new_mem = allocate_internal_buffer(target_layout, i, need_reset, need_lockable, buffer_descs[i].m_shareable, entry.backing.get());
            entry.backing = new_mem;
            entry.reinterpreted = new_mem;
            entry.max_bytes = new_mem->size();
            if (i < _intermediates_memory.size()) {
                _intermediates_memory[i] = new_mem;
                _max_intermediates_memory_sizes[i] = entry.max_bytes;
            } else {
                // i-th layout has not been allocated yet
                _intermediates_memory.push_back(new_mem);
                _max_intermediates_memory_sizes.push_back(entry.max_bytes);
            }
            set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
            GPU_DEBUG_CODE(memalloc_info += (((_intermediates_memory.size() > 1) ? ("i" + to_string(i) + ":") : "") +
                                             (_intermediates_memory[i]->from_memory_pool ? "from_pool" : "new_alloc")));
        }
    }
    GPU_DEBUG_PROFILED_STAGE_MEMALLOC_INFO(memalloc_info);
}


bool primitive_inst::try_bind_remote_permute_output(const layout& actual_layout) {
    const auto& users = get_user_insts();

    if (can_be_optimized() || !is_dynamic() || is_input() || is_output() || is_constant() || has_inner_networks() ||
        get_node().is_type<mutable_data>() || dynamic_cast<memory_state::variable*>(this) ||
        _outputs.size() != 1 || users.size() != 1) {
        return false;
    }

    auto* permute_inst = users.front();
    if (!permute_inst->get_node().is_type<permute>() || permute_inst->is_output() ||
        !permute_inst->get_node().is_runtime_skippable() || permute_inst->_impl_params->has_fused_primitives() ||
        permute_inst->_impl_params->get_input_layout(0).data_type != permute_inst->_impl_params->get_output_layout().data_type ||
        permute_inst->_outputs.size() != 1 || !permute_inst->output_memory_ptr() ||
        !get_network().is_output_remote_memory(*permute_inst->output_memory_ptr())) {
        return false;
    }

    // The permute skip decision is only final after its runtime shape is updated. If it can skip,
    // this producer writes directly into the remote destination; otherwise the alias is detached
    // and the permute executes with distinct producer and output memories.
    if (!permute_inst->_update_shape_done_by_other) {
        permute_inst->update_shape();
        permute_inst->_update_shape_done_by_other = true;
    }

    permute_inst->do_runtime_skip_permute();
    auto remote_memory = permute_inst->output_memory_ptr();
    const bool can_bind_remote = permute_inst->can_be_optimized() && actual_layout.bytes_count() <= remote_memory->size();
    if (can_bind_remote) {
        const bool memory_changed = !_outputs[0] ||
            !get_network().get_engine().is_the_same_buffer(*_outputs[0], *remote_memory);
        if (memory_changed && _outputs[0] && !_remote_permute_output_alias &&
            get_node().get_program().get_config().get_enable_memory_pool()) {
            get_network().get_memory_pool().release_memory(_outputs[0].get(),
                                                           get_node().get_unique_id(),
                                                           get_node().id(),
                                                           get_network_id());
        }
        _outputs[0] = get_network().get_engine().reinterpret_buffer(*remote_memory, actual_layout);
        _remote_permute_output_alias = _outputs[0];
        _max_output_layout_count[0] = remote_memory->size() / data_type_traits::size_of(actual_layout.data_type);
        _mem_allocated = false;
        if (memory_changed) {
            set_flag(ExecutionFlags::MEMORY_CHANGED);
        }
        GPU_DEBUG_TRACE_DETAIL << id() << ": use runtime-skippable permute user's remote tensor memory "
                               << _outputs[0]->buffer_ptr() << std::endl;
        return true;
    }

    permute_inst->set_can_be_optimized(false);
    if (_outputs[0] && get_network().get_engine().is_the_same_buffer(*_outputs[0], *remote_memory)) {
        clear_output_memory();
        _mem_allocated = false;
    }

    return false;
}

void primitive_inst::realloc_outputs_for_stateless_kv() {
    const auto& users = get_user_insts();
    const auto output_it = std::find_if(users.begin(), users.end(), [](primitive_inst* user) {
        return user->is_output() && user->get_node().is_type<reorder>() && 
            user->get_node().get_dependency_with_port(0).second == 0;
    });
    OPENVINO_ASSERT(output_it != users.end(), "[GPU] stateless_kv should directly connect to an output");
    primitive_inst& result = **output_it;

    const auto& past_layout = _impl_params->get_input_layout();
    const auto& mid_layout = _impl_params->get_output_layout(0);  // output to present_kv
    const auto& target_layout = _impl_params->get_output_layout(1);  // output to sdpa

    if (result.is_dynamic()) {
        if (!result._update_shape_done_by_other) {
            result.update_shape();
            result._update_shape_done_by_other = true;
        }
    }
    if (!result.output_memory_ptr() || past_layout != mid_layout) {
        result.set_can_be_optimized(false);
    }
    result.realloc_if_needed();

    const bool past_empty = past_layout.count() == 0;
    const auto past_tensor = input_memory_ptr(0);
    OPENVINO_ASSERT(past_empty || past_tensor, "[GPU] Input memory is not prepared for stateless_kv node ", id());
    const auto present_tensor = result.output_memory_ptr();
    OPENVINO_ASSERT(present_tensor, "[GPU] Output memory of ", result.id(), " is not prepared for stateless_kv node ", id());
    auto& engine = _network.get_engine();
    auto& memory_pool = get_network().get_memory_pool();
    // output[0] may be cleared outside, conservatively treat output[1] as a separate buffer only when output[0] exists and not aliased.
    const bool own_output1 = _outputs[0] && _outputs[1] && !engine.is_the_same_buffer(*_outputs[0], *_outputs[1]);
    const auto is_same = present_tensor && !past_empty && engine.is_the_same_buffer(*present_tensor, *past_tensor);
    const auto& present_layout = result._impl_params->get_output_layout();
    const auto same_placement = [&]() {
        return past_layout.data_type == mid_layout.data_type && past_layout.format == mid_layout.format &&
               past_layout.get_pitches() == mid_layout.get_pitches() && past_layout.get_linear_offset() == mid_layout.get_linear_offset();
    };
    // The Result buffer may be a caller buffer that is also one of our inputs; check our own restrictions.
    const auto aliases_restricted_input = [&]() {
        const auto& deps = dependencies();
        for (size_t i = 0; i < deps.size() && i < inputs_memory_count(); ++i) {
            const auto dep_memory = input_memory_ptr(i);
            if (!dep_memory || !engine.is_the_same_buffer(*present_tensor, *dep_memory)) {
                continue;
            }
            for (const auto* dep = deps[i].first; dep != nullptr;) {
                if (_runtime_memory_dependencies.contains(static_cast<uint32_t>(dep->get_node().get_unique_id()))) {
                    return true;
                }
                dep = dep->can_be_optimized() && !dep->dependencies().empty() ? dep->dependencies().front().first : nullptr;
            }
        }
        return false;
    };
    // Write present into a private buffer when the Result buffer can't hold our output in place:
    // a different element type or format, a restricted input, or past whose elements would move.
    const auto use_private_present = present_layout.data_type != mid_layout.data_type || present_layout.format != mid_layout.format ||
                                     aliases_restricted_input() || (is_same && !same_placement());

    if (_outputs[0] && _mem_allocated) {
        const auto reuse_private_present = use_private_present && mid_layout.get_linear_size() <= _max_output_layout_count[0];
        GPU_DEBUG_TRACE_DETAIL << id() << ": current private_present, max=" << _max_output_layout_count[0] << " needs=" << mid_layout.get_linear_size()
                               << " => " << (reuse_private_present ? "reuse" : "release") << std::endl;
        if (!reuse_private_present) {
            memory_pool.release_memory(_outputs[0].get(), get_node().get_unique_id(), get_node().id(), get_network_id());
            _mem_allocated = false;
            _outputs[0] = {};
        }
    } else {
        _outputs[0] = {};
    }
    // _outputs[0] exists means it's reused
    if (use_private_present) {
        // The Result stays a real reorder and copies the private present into its own buffer.
        result.set_can_be_optimized(false);
        if (!_outputs[0]) {
            auto& sp = *get_network().get_shape_predictor();
            const auto prealloc = sp.predict_preallocation_shape(id(), mid_layout, false);
            auto alloc_params = *_impl_params;
            auto& alloc_layout = alloc_params.output_layouts[0];
            if (prealloc.first && sp.can_preallocate(ov::shape_size(prealloc.second) * data_type_traits::size_of(mid_layout.data_type))) {
                alloc_layout = mid_layout.clone_with_other_shape(prealloc.second);
            }
            if (alloc_layout.get_linear_size() < mid_layout.get_linear_size()) {
                alloc_layout = mid_layout;
            }
            _outputs[0] = allocate_output(engine,
                                          memory_pool,
                                          get_node(),
                                          alloc_params,
                                          _runtime_memory_dependencies,
                                          get_network_id(),
                                          get_network().is_internal(),
                                          0,
                                          false,
                                          is_output_buffer(this, true),
                                          nullptr,
                                          true);
            _max_output_layout_count[0] = alloc_layout.get_linear_size();
            _mem_allocated = true;
            set_flag(ExecutionFlags::MEMORY_CHANGED);
        }
        _outputs[0] = engine.reinterpret_buffer(*_outputs[0], mid_layout);
    } else {
        if (mid_layout == present_layout) {
            result.set_can_be_optimized(true);
        }
        _max_output_layout_count[0] = result._max_output_layout_count[0];
        _outputs[0] = present_tensor;
    }
    GPU_DEBUG_TRACE_DETAIL << id() << ": input[" << (past_tensor ? past_tensor->buffer_ptr() : nullptr) << "]("
                           << (past_tensor ? past_tensor->get_layout().to_short_string() : "") << ") and output["
                           << (present_tensor ? present_tensor->buffer_ptr() : nullptr) << "]("
                           << (present_tensor ? present_tensor->get_layout().to_short_string() : "") << ")(" << result.id() << ") same:" << is_same
                           << std::endl;
    GPU_DEBUG_TRACE_DETAIL << id() << ": input[" << past_layout.to_short_string() << "] -> mid[" << mid_layout.to_short_string() << "]["
                           << target_layout.to_short_string() << "] -> output[" << present_layout.to_short_string() << "](" << result.id()
                           << ") opt:" << result.can_be_optimized() << std::endl;

    const auto& state = downcast<stateless_kv_inst>(*this).get_runtime_state();
    OPENVINO_ASSERT(state.has_value(), "[GPU] stateless_kv runtime state wasn't initialized before output allocation");
    const auto is_rolling = state->is_rolling();
    const auto is_overflow = state->is_capacity_overflow();
    GPU_DEBUG_TRACE_DETAIL << id() << ": runtime state" << (is_overflow ? "(overflow)" : "") << (is_rolling ? "(rolling)" : "")
                           << ": past=" << state->past_seq_len << " present=" << state->present_seq_len << " new=" << state->new_token_size
                           << ", front_idx: past=" << state->past_front_idx << " present=" << state->present_front_idx << " sdpa=" << state->sdpa_front_idx
                           << std::endl;

    if (own_output1) {
        const auto concat_axis = ov::util::normalize(get_typed_desc<stateless_kv>()->concat_axis, target_layout.get_rank());
        const auto current_len = target_layout.get_partial_shape()[concat_axis].get_length();
        const auto last_len = _outputs[1]->get_layout().get_partial_shape()[concat_axis].get_length();
        const auto layout_match = target_layout == _outputs[1]->get_layout();
        const auto reuse_output1 = is_overflow && layout_match;
        GPU_DEBUG_TRACE_DETAIL << id() << ": current_len=" << current_len << " last_len=" << last_len << ", layout " << (layout_match ? "match" : "changed")
                               << ", sdpa buffer:" << (reuse_output1 ? " reuse" : " release") << std::endl;
        if (!reuse_output1) {
            memory_pool.release_memory(_outputs[1].get(), get_node().get_unique_id(), get_node().id(), _network.get_id());
            _outputs[1] = nullptr;
            _max_output_layout_count[1] = 0;
        }
    } else {
        _outputs[1] = nullptr;
    }
    // _outputs[1] exists means it's reused
    if (!is_overflow) {
        GPU_DEBUG_TRACE_DETAIL << id() << ": use present output as SDPA output for non-overflow update" << std::endl;
        _outputs[1] = engine.reinterpret_buffer(*_outputs[0], target_layout);
        _max_output_layout_count[1] = target_layout.get_linear_size();
    } else {
        if (!_outputs[1]) {
            GPU_DEBUG_TRACE_DETAIL << id() << ": allocate independent SDPA output for capacity overflow update, required=" << target_layout.bytes_count()
                                   << std::endl;
            _outputs[1] = allocate_output(engine,
                                          memory_pool,
                                          get_node(),
                                          *_impl_params,
                                          _runtime_memory_dependencies,
                                          get_network_id(),
                                          get_network().is_internal(),
                                          1,
                                          false,
                                          is_output_buffer(this, true),
                                          nullptr,
                                          true);
            _max_output_layout_count[1] = target_layout.get_linear_size();
            set_flag(ExecutionFlags::MEMORY_CHANGED);
        }
    }
}

void primitive_inst::realloc_outputs(bool prev_execution_skipped) {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("realloc_outputs: " + id()));
    GPU_DEBUG_PROFILED_STAGE(instrumentation::pipeline_stage::memory_allocation);

    if (_can_use_realloc_outputs_cache && !prev_execution_skipped && !can_be_optimized() && !_remote_permute_output_alias) {
        const bool any_fc_fused_user_already_updated = std::any_of(
            _fc_users_where_this_is_fused_dep.begin(),
            _fc_users_where_this_is_fused_dep.end(),
            [](const primitive_inst* u) { return u->_update_shape_done_by_other; });
        if (!any_fc_fused_user_already_updated && !_impl_params->output_layouts.empty() &&
            _impl_params->output_layouts[0].is_static()) {
            const bool is_self_fc = get_node().type()->has_fake_alignment();
            for (size_t s = 0; s < kReallocOutputsCacheCapacity; ++s) {
                auto& entry = _realloc_outputs_lru[s];
                if (!entry.valid) {
                    continue;
                }
                if (!fast_layouts_equal(entry.output_layouts_key, _impl_params->output_layouts)) {
                    continue;
                }
                if (is_self_fc) {
                    if (_impl_params->input_layouts.empty() ||
                        !fast_layout_equal(entry.fc_self_in0_layout, _impl_params->input_layouts[0])) {
                        continue;
                    }
                    const bool cur_rolled_back = entry.fc_self_req_dep0_count > 0 &&
                                                 !dependencies().empty() &&
                                                 dep_memory(0).get_layout().is_static() &&
                                                 (fast_static_count(dep_memory(0).get_layout()) < entry.fc_self_req_dep0_count);
                    if (cur_rolled_back != entry.fc_self_rolled_back) {
                        continue;
                    }
                }
                bool outer_deps_match = (entry.fc_outer_dep_layouts.size() == _fc_outer_deps_for_realloc_cache.size());
                for (size_t k = 0; outer_deps_match && k < _fc_outer_deps_for_realloc_cache.size(); ++k) {
                    const auto* dep_inst = _fc_outer_deps_for_realloc_cache[k].first;
                    const auto dep_port = static_cast<size_t>(_fc_outer_deps_for_realloc_cache[k].second);
                    if (!fast_layout_equal(entry.fc_outer_dep_layouts[k], dep_inst->_impl_params->get_output_layout(dep_port))) {
                        outer_deps_match = false;
                    }
                }
                if (!outer_deps_match) {
                    continue;
                }

                const size_t n_out = entry.reinterpreted_outputs.size();
                if (n_out != _outputs.size()) {
                    continue;
                }
                bool buffers_valid = true;
                for (size_t i = 0; i < n_out; ++i) {
                    if (!_outputs[i]) {
                        buffers_valid = false;
                        break;
                    }
                    const auto& cur_tracker = _outputs[i]->get_mem_tracker();
                    if (!cur_tracker || entry.trackers[i].expired() || entry.trackers[i].lock() != cur_tracker ||
                        _outputs[i]->buffer_ptr() != entry.raw_ptrs[i]) {
                        buffers_valid = false;
                        break;
                    }
                    const size_t new_bw = entry.actual_bitwidths[i];
                    const size_t max_count_for_dt =
                        (new_bw > 0 && _outputs[i]->get_layout().data_type != entry.reinterpreted_outputs[i]->get_layout().data_type)
                            ? ((cur_tracker->size() * 8) / new_bw)
                            : _max_output_layout_count[i];
                    if (entry.required_counts[i] > max_count_for_dt) {
                        buffers_valid = false;
                        break;
                    }
                    const size_t max_output_bytes = (max_count_for_dt * new_bw + 7) >> 3;
                    if (max_output_bytes > _cached_reclaim_min_size && entry.required_counts[i] * 10 < max_count_for_dt) {
                        buffers_valid = false;
                        break;
                    }
                }
                if (!buffers_valid) {
                    continue;
                }

                entry.lru_tick = ++_realloc_outputs_lru_clock;
                for (size_t i = 0; i < n_out; ++i) {
                    if (_outputs[i]->get_layout().data_type != entry.reinterpreted_outputs[i]->get_layout().data_type &&
                        entry.actual_bitwidths[i] > 0) {
                        _max_output_layout_count[i] = (_outputs[i]->get_mem_tracker()->size() * 8) / entry.actual_bitwidths[i];
                    }
                    _outputs[i] = entry.reinterpreted_outputs[i];
                }
                _mem_allocated = true;
                GPU_DEBUG_PROFILED_STAGE_MEMALLOC_INFO("reuse_buffer");
                return;
            }
        }
    }

    const auto& users = get_user_insts();
    if (users.size() == 1 && users.front()->get_node().is_type<concatenation>() && users.front()->get_node().is_runtime_skippable()) {
        auto* concat_inst = users.front();
        if (concat_inst->can_be_optimized()) {
            if (!concat_inst->_allocation_done_by_other) {
                concat_inst->realloc_if_needed();
                concat_inst->_allocation_done_by_other = true;
            }
            this->_outputs[0] = concat_inst->_outputs[0];
            GPU_DEBUG_TRACE_DETAIL << id() << ": use concat user's memory " << this->_outputs[0]->buffer_ptr() << std::endl;
            return;
        }
        if (!_outputs.empty() && _outputs[0] != nullptr && !concat_inst->_outputs.empty() && concat_inst->_outputs[0] != nullptr &&
            get_network().get_engine().is_the_same_buffer(*_outputs[0], *concat_inst->_outputs[0])) {
            // In-place concat optimization is rejected now, but a previous execution with this optimization
            // may have the same memory aliased to its deps' outputs and itself's output. In this case, we
            // need to reallocate the memory for this node to avoid memory corruption.
            GPU_DEBUG_TRACE_DETAIL << id() << ": reallocate memory for concat " << concat_inst->id() << " after rejected in-place concat" << std::endl;
            clear_output_memory();
        }
    }

    // Update param if fake_alignment is available. For the types without a fake alignment the params would be a plain copy,
    // so these nodes copy just the output layouts and build full params only if they allocate.
    const bool use_fake_aligned_params = get_node().type()->has_fake_alignment();
    // Both branches are prvalues, so nothing is copied (kernel_impl_params has no move constructor); the default one is cheap.
    auto fake_aligned_params = use_fake_aligned_params ? get_fake_aligned_params_if_possible(get_node(), *_impl_params) : kernel_impl_params();
    // A copy, not _impl_params->output_layouts itself: the code below enlarges these layouts to the allocation size (FC users'
    // fake-aligned input, dynamic quantize scales, preallocation), while the users read _impl_params' layouts as their input shapes.
    auto updated_output_layouts = use_fake_aligned_params ? fake_aligned_params.output_layouts : _impl_params->output_layouts;

    const auto& actual_layouts = updated_output_layouts;
    OPENVINO_ASSERT(actual_layouts[0].is_static(), "[GPU] Can't realloc mem for dynamic layout");

    if (try_bind_remote_permute_output(actual_layouts[0])) {
        return;
    }

    if (_remote_permute_output_alias) {
        if (_outputs[0] && get_network().get_engine().is_the_same_buffer(*_outputs[0], *_remote_permute_output_alias)) {
            clear_output_memory();
            _mem_allocated = false;
            set_flag(ExecutionFlags::MEMORY_CHANGED);
        }
        _remote_permute_output_alias.reset();
    }

    // stateless_kv picks both outputs from its Result in realloc_outputs_for_stateless_kv().
    // Other multi-output nodes allocate their outputs below: only _outputs[0] could take the user's memory.
    if (!get_node().is_type<stateless_kv>() && actual_layouts.size() == 1 && users.size() == 1 && users.front()->get_node().is_type<reorder>() &&
        users.front()->can_be_optimized()) {
        auto* reorder_inst = users.front();
        if (reorder_inst->is_output() && reorder_inst->output_memory_ptr() && get_network().has_output_remote_memory_ptr(reorder_inst->id()) &&
            get_network().get_engine().is_the_same_buffer(get_network().get_output_remote_memory(reorder_inst->id()), reorder_inst->output_memory())) {
            if (actual_layouts[0].get_linear_size() <= reorder_inst->get_max_output_layout_count()) {
                this->_outputs[0] = reorder_inst->_outputs[0];
                GPU_DEBUG_TRACE_DETAIL << id() << ": use reorder user's remote tensor memory " << this->_outputs[0]->buffer_ptr() << std::endl;
                return;
            }
            GPU_DEBUG_TRACE_DETAIL << reorder_inst->id() << " cannot be optimized for the mismatch between input layout and output layout" << std::endl;
            reorder_inst->set_can_be_optimized(false);
        }
    }

    // input_layout node is supposed to always use external memory in dynamic case
    if (get_node().is_type<input_layout>()) {
        return;
    }

    if (get_node().is_type<stateless_kv>()) {
        realloc_outputs_for_stateless_kv();
        return;
    }

    // Forward probe: walk through single-user optimized chains to find an output
    // node with an external output memory block (ext_block).  If found, use the
    // ext_block memory directly so this node's kernel writes into it, achieving
    // zero-copy.  This handles arbitrary-depth chains like:
    //   ComputeNode -> Reshape(opt) -> Reorder(opt) -> Result(opt, ext_block)
    // Only _outputs[0] is bound, so multi-output nodes allocate their outputs below.
    if (actual_layouts.size() == 1) {
        auto* cursor = this;
        while (cursor->get_user_insts().size() == 1 && cursor->get_user_insts().front()->can_be_optimized()) {
            auto* next = cursor->get_user_insts().front();
            if (next->is_output()) {
                auto* ext_block = get_network().get_output_memory_block(next->id());
                if (ext_block) {
                    ext_block->resize(actual_layouts[0]);
                    _outputs[0] = ext_block->memory();
                    _max_output_layout_count[0] = _outputs[0]->get_mem_tracker()->size() / cldnn::data_type_traits::size_of(actual_layouts[0].data_type);
                    GPU_DEBUG_TRACE_DETAIL << id() << ": use ext output memory block via forward probe -> " << next->id() << " - "
                                           << actual_layouts[0].get_linear_size() << "/" << _max_output_layout_count[0] << std::endl;
                    GPU_DEBUG_PROFILED_STAGE_MEMALLOC_INFO("ext_output_block_via_forward_probe");
                    return;
                }
                break;  // output node without ext_block — stop probing
            }
            // Stop at runtime-skippable nodes: their can_be_optimized() is
            // tentative and may flip to false once their prepare_primitive runs.
            if (next->get_node().is_runtime_skippable()) {
                break;
            }
            cursor = next;
        }
    }

    auto& sp = *get_network().get_shape_predictor();
    std::vector<size_t> dt_sizes_in_B;
    for (size_t i = 0; i < actual_layouts.size(); ++i) {
        dt_sizes_in_B.push_back(ov::element::Type(actual_layouts[i].data_type).size());
    }
    // read_value/assign nodes are supposed to always use variable memory
    if (auto* stateful_prim = dynamic_cast<memory_state::variable*>(this)) {
        const auto& variable_id = stateful_prim->variable_id();
        auto& variable = get_network().get_variable(variable_id);
        if (get_node().is_type<kv_cache>()) {
            // Reuse state memory as output for kv cache if possible
            // otherwise clear _outputs for the cases when mem was reused previously
            if (_impl_params->can_be_optimized()) {
                GPU_DEBUG_TRACE_DETAIL << id() << " : realloc_if_needed: Set kvcache output memory as variable memory " << variable.get_memory()->buffer_ptr()
                                       << " (ptr: " << variable.get_memory()->buffer_ptr() << ", actual_size: " << variable.get_actual_mem_size() / 8
                                       << " bytes" << ", variable layout " << variable.get_layout().to_short_string() << ")" << std::endl;

                _outputs[0] = variable.get_memory();

                if (auto* compressed_cache_variable = dynamic_cast<ov::intel_gpu::VariableStateIndirectKVCacheCompressed*>(&variable)) {
                    _outputs[2] = compressed_cache_variable->get_compression_scale_state()->get_memory();

                    if (compressed_cache_variable->has_zp_state()) {
                        _outputs[3] = compressed_cache_variable->get_compression_zp_state()->get_memory();
                    }
                }

                // To record shape predictor
                for (size_t j = 0; j < _impl_params->output_layouts.size(); ++j) {
                    sp.predict_preallocation_shape(id(), _impl_params->output_layouts[j], true, j);
                }
                GPU_DEBUG_PROFILED_STAGE_MEMALLOC_INFO("can_be_optimized");
                return;
            }
            if (_outputs[0] && variable.get_memory() && get_network().get_engine().is_the_same_buffer(*_outputs[0], *variable.get_memory())) {
                GPU_DEBUG_TRACE_DETAIL << id() << " : realloc_if_needed: Reset output mem" << std::endl;
                for (size_t j = 0; j < _impl_params->output_layouts.size(); ++j) {
                    _outputs[j] = nullptr;
                    _max_output_layout_count[j] = 0;
                }
            } else {
                GPU_DEBUG_TRACE_DETAIL << id() << " : realloc_if_needed: can_be_optimized = false and memories are not being shared" << std::endl;
                if (!get_network().is_reuse_variable_mem()) {
                    GPU_DEBUG_TRACE_DETAIL << "Update output mem with new variable mem" << std::endl;
                    _outputs[0] = variable.get_memory();
                    _max_output_layout_count[0] = variable.get_actual_mem_size() / dt_sizes_in_B[0];

                    if (auto* compressed_cache_variable = dynamic_cast<ov::intel_gpu::VariableStateIndirectKVCacheCompressed*>(&variable)) {
                        _outputs[2] = compressed_cache_variable->get_compression_scale_state()->get_memory();

                        if (compressed_cache_variable->has_zp_state()) {
                            _outputs[3] = compressed_cache_variable->get_compression_zp_state()->get_memory();
                        }
                    }
                } else {
                    GPU_DEBUG_TRACE_DETAIL << "Can reuse variable mem of prev request" << std::endl;
                }
            }
        } else {
            variable.set_layout(_impl_params->output_layouts[0]);
            GPU_DEBUG_TRACE_DETAIL << id() << ": Update variable (ptr: " << variable.get_memory()->buffer_ptr()
                                   << ", actual_size:" << variable.get_actual_mem_size() << " bytes"
                                   << ", variable layout:" << variable.get_layout().to_short_string() << ")" << std::endl;

            if (auto* compressed_cache_variable = dynamic_cast<ov::intel_gpu::VariableStateIndirectKVCacheCompressed*>(&variable)) {
                compressed_cache_variable->get_compression_scale_state()->set_layout(_impl_params->output_layouts[1]);

                if (compressed_cache_variable->has_zp_state()) {
                    compressed_cache_variable->get_compression_zp_state()->set_layout(_impl_params->output_layouts[2]);
                }
            }
        }
        // For nodes that can be optimized, variable memory is used as output memory
        // so there is no need for output memory reallocation
        if (can_be_optimized()) {
            _max_output_layout_count[0] = variable.get_actual_mem_size() / dt_sizes_in_B[0];

            if (auto* compressed_cache_variable = dynamic_cast<ov::intel_gpu::VariableStateIndirectKVCacheCompressed*>(&variable)) {
                const size_t scale_idx = get_node().is_type<read_value>() ? 1 : 2;  // kv_cache or read_value
                _max_output_layout_count[scale_idx] = compressed_cache_variable->get_compression_scale_state()->get_actual_mem_size() / dt_sizes_in_B[1];
                if (compressed_cache_variable->has_zp_state()) {
                    _max_output_layout_count[scale_idx + 1] = compressed_cache_variable->get_compression_zp_state()->get_actual_mem_size() / dt_sizes_in_B[2];
                }
            }
            GPU_DEBUG_PROFILED_STAGE_MEMALLOC_INFO("can_be_optimized");
            return;
        }
    }

    // Update output layout with respect to FC's fake alignment
    auto updated_layouts = actual_layouts;
    auto is_fused_prim_of_user = [](const primitive_inst* user, const primitive_id& id) -> bool {
        for (const auto& p : user->get_node().get_fused_primitives()) {
            if (p.has_outer_dep()) {
                const auto start_idx = p.outer_dep_start_idx;
                // exclude fused_node from total_num_deps
                const auto end_idx = p.outer_dep_start_idx + p.total_num_deps - 1;
                for (size_t idx = start_idx; idx < end_idx; idx++) {
                    if (user->get_node().get_dependency(idx).id() == id) {
                        return true;
                    }
                }
            }
        }
        return false;
    };
    // A skipped node takes its input's memory right below and returns, so the sizing would be thrown away; its FC users
    // then run update_shape() themselves. Except an FC user whose shape was already updated by its input[0] producer:
    // it skips its own update_shape(), so a skipped node that is its fused-op input must still refresh it below.
    const bool reuses_input_memory =
        !get_node().is_type<concatenation>() && (get_node().is_runtime_skippable() || get_node().is_type<crop>()) && can_be_optimized() &&
        std::none_of(get_user_insts().begin(), get_user_insts().end(), [&](const primitive_inst* user) {
            return user->get_node().is_type<fully_connected>() && user->is_dynamic() && user->_update_shape_done_by_other &&
                   is_fused_prim_of_user(user, id());
        });
    std::vector<cldnn::primitive_inst*> user_insts;
    if (!reuses_input_memory) {
        const auto& user_insts_origin = get_user_insts();
        for (const auto& user : user_insts_origin) {
            auto uid = user->id();
            if (user->get_node().is_type<fully_connected>() && user->is_dynamic() && user->_deps[0].first == this &&
                std::find_if(user_insts_origin.begin(), user_insts_origin.end(), [&](cldnn::primitive_inst* uu) {
                    return std::any_of(uu->_deps.begin(), uu->_deps.end(), [&uid](auto dep_inst) {
                        return dep_inst.first->id() == uid;
                    });
                }) != user_insts_origin.end()) {
                user_insts.insert(user_insts.begin(), user);
            } else {
                user_insts.push_back(user);
            }
        }
        OPENVINO_ASSERT(user_insts.size() == user_insts_origin.size(), "Should have same size between ", user_insts.size(), " and ", user_insts_origin.size());
    }
    for (auto* user : user_insts) {
        // Since fake alignment is applicable for input tensor as well, make sure we allocate enough memory
        // to prevent reading beyond the allocated memory bounds
        if (user->get_node().is_type<fully_connected>() && user->is_dynamic()) {
            if (user->_deps[0].first == this || (is_fused_prim_of_user(user, id()) && user->_update_shape_done_by_other)) {
                size_t dep_idx = 0;
                for (const auto& dep : user->_deps) {
                    if (dep.first->id() == id()) {
                        dep_idx = dep.second;
                        break;
                    }
                }
                GPU_DEBUG_TRACE_DETAIL << id() << "'s " << dep_idx << "-th output is " << user->id() << "'s input" << std::endl;
                GPU_DEBUG_TRACE_DETAIL << "Check fc user " << user->id() << "'s fake alignment-ed input size" << std::endl;
                // Setting update_shape_done_by_other to false before running update_shape,
                // since update_Shape is already called in realloc_if_needed of current node's dep node
                // but current node's output layout is not updated to the this user node yet.
                user->_update_shape_done_by_other = false;
                bool prev_shape_changed = user->get_flag(ExecutionFlags::SHAPE_CHANGED);
                user->update_shape();
                // Set again shape_change status if shape is changed in the prev udpate_shape() for this user node.
                if (prev_shape_changed) {
                    user->set_flag(ExecutionFlags::SHAPE_CHANGED);
                }
                user->_update_shape_done_by_other = true;
                if (user->_deps[0].first == this) {
                    const size_t primary_port = static_cast<size_t>(user->_deps[0].second);
                    auto fc_impl_params = *user->_impl_params;
                    auto fc_input_layout = user->get_node().type()->get_fake_aligned_params(fc_impl_params).input_layouts[0];
                    if (fc_input_layout.bytes_count() > updated_layouts[primary_port].bytes_count()) {
                        GPU_DEBUG_TRACE_DETAIL << id() << ": increase output layout allocation size from "
                                               << actual_layouts[primary_port].to_short_string() << " -> "
                                               << fc_input_layout.to_short_string() << " to meet the input buffer alignment requirements for FC\n";
                        updated_layouts[primary_port] = fc_input_layout;
                    }

                    // dynamic quantization is only applied to activation of FC
                    if (get_node().is_type<dynamic_quantize>()) {
                        const auto& desc = get_node().as<dynamic_quantize>().get_primitive();
                        auto dyn_quan_layouts = dynamic_quantize_inst::__calc_output_layouts<ov::PartialShape>(get_node().as<dynamic_quantize>(),
                                                                                                                updated_layouts[primary_port],
                                                                                                                desc->attrs);
                        // Scale, zero-point and precomputed-reduction outputs are read with the fake-aligned row count.
                        for (size_t i = 1; i < dyn_quan_layouts.size() && i < updated_layouts.size(); ++i) {
                            GPU_DEBUG_TRACE_DETAIL << "update layout of dynamic quantize output[" << i << "] "
                                                   << dyn_quan_layouts[i].to_short_string() << std::endl;
                            updated_layouts[i] = dyn_quan_layouts[i];
                            updated_output_layouts[i] = dyn_quan_layouts[i];
                        }
                    } else if (primary_port == 0 && updated_layouts.size() > 1 &&
                               !cldnn::data_type_traits::is_floating_point(updated_layouts[0].data_type) &&
                               get_node().has_fused_primitives() &&
                               get_node().get_fused_primitives().back().is_type<dynamic_quantize>()) {
                        ov::op::internal::DynamicQuantize dq_op;
                        dq_op.set_attrs(get_node().get_fused_primitives().back().typed_desc<dynamic_quantize>()->attrs);
                        const auto dq_shapes = ov::op::internal::DynamicQuantize::shape_infer(&dq_op, {updated_layouts[0].get_partial_shape()});
                        for (size_t i = 1; i < dq_shapes.size() && i < updated_layouts.size(); ++i) {
                            updated_layouts[i].set_partial_shape(dq_shapes[i]);
                            updated_output_layouts[i].set_partial_shape(dq_shapes[i]);
                        }
                    }
                }
            }
        } else if (updated_layouts.size() > 1 &&
                   get_node().is_type<rms>() &&
                   get_node().has_fused_primitives() &&
                   get_node().get_fused_primitives().back().is_type<dynamic_quantize>() &&
                   user->get_node().is_type<reshape>() &&
                   user->can_be_optimized() &&
                   user->get_user_insts().size() == 1 &&
                   !user->_deps.empty() &&
                   user->_deps[0].first == this &&
                   user->_deps[0].second == 0) {
            auto* fc_user = user->get_user_insts().front();
            auto can_safely_refresh_reshape = [this](const primitive_inst* r_inst) {
                return std::all_of(r_inst->_deps.begin() + 1, r_inst->_deps.end(), [this](const auto& d) {
                    return d.first != nullptr && (!d.first->is_dynamic() || d.first->_exec_order_idx < _exec_order_idx);
                });
            };
            if (fc_user->get_node().is_type<fully_connected>() && fc_user->is_dynamic() &&
                !fc_user->_deps.empty() && fc_user->_deps[0].first == user &&
                can_safely_refresh_reshape(user)) {
                auto refresh_inst_shape = [](primitive_inst* inst) {
                    inst->_update_shape_done_by_other = false;
                    const bool prev_sc = inst->get_flag(ExecutionFlags::SHAPE_CHANGED);
                    inst->update_shape();
                    if (prev_sc) {
                        inst->set_flag(ExecutionFlags::SHAPE_CHANGED);
                    }
                    inst->_update_shape_done_by_other = true;
                };

                refresh_inst_shape(user);
                for (auto* sib : get_user_insts()) {
                    if (sib != user && sib->get_node().is_type<reshape>() && sib->can_be_optimized() &&
                        sib->get_user_insts().size() == 1 && sib->get_user_insts().front() == fc_user &&
                        !sib->_deps.empty() && sib->_deps[0].first == this && sib->_deps[0].second > 0 &&
                        can_safely_refresh_reshape(sib)) {
                        refresh_inst_shape(sib);
                    }
                }
                refresh_inst_shape(fc_user);

                auto fc_aligned_lay = fc_user->get_node().type()->get_fake_aligned_params(*fc_user->_impl_params).input_layouts[0];
                const auto& cur_ps = updated_layouts[0].get_partial_shape();
                if (fc_aligned_lay.bytes_count() > updated_layouts[0].bytes_count() &&
                    cur_ps.rank().is_static() && cur_ps.size() == 2 && cur_ps[1].is_static() && cur_ps[1].get_length() > 0) {
                    const size_t elem_sz = cldnn::data_type_traits::size_of(updated_layouts[0].data_type);
                    const size_t row_bytes = static_cast<size_t>(cur_ps[1].get_length()) * elem_sz;
                    const size_t aligned_rows = cldnn::ceil_div(fc_aligned_lay.bytes_count(), row_bytes);
                    updated_layouts[0] = layout{ov::PartialShape{static_cast<int64_t>(aligned_rows), cur_ps[1].get_length()},
                                                updated_layouts[0].data_type,
                                                updated_layouts[0].format};
                    updated_output_layouts[0] = updated_layouts[0];

                    if (!cldnn::data_type_traits::is_floating_point(updated_layouts[0].data_type)) {
                        ov::op::internal::DynamicQuantize dq_op;
                        dq_op.set_attrs(get_node().get_fused_primitives().back().typed_desc<dynamic_quantize>()->attrs);
                        const auto dq_shapes = ov::op::internal::DynamicQuantize::shape_infer(&dq_op, {updated_layouts[0].get_partial_shape()});
                        for (size_t i = 1; i < dq_shapes.size() && i < updated_layouts.size(); ++i) {
                            updated_layouts[i].set_partial_shape(dq_shapes[i]);
                            updated_output_layouts[i].set_partial_shape(dq_shapes[i]);
                        }
                    }
                }
            }
        }
    }

    // Clear out memory if was previously reused, but now primitive can't be optimized
    if (!get_node().is_type<concatenation>() && (get_node().is_runtime_skippable() || get_node().is_type<crop>())) {
        std::function<void(cldnn::primitive_inst*, cldnn::memory::ptr)> reset_user_output_memory = [&](cldnn::primitive_inst* curr_inst,
                                                                                                       cldnn::memory::ptr target_mem_ptr) {
            for (const auto& user_inst : curr_inst->get_user_insts()) {
                auto curr_output_memory_ptr = user_inst->output_memory_ptr(0);
                if (user_inst->can_be_optimized() &&
                    (curr_output_memory_ptr && get_network().get_engine().is_the_same_buffer(*curr_output_memory_ptr, *target_mem_ptr))) {
                    user_inst->clear_output_memory();
                    reset_user_output_memory(user_inst, target_mem_ptr);
                }
            }
        };
        if (can_be_optimized()) {
            if (get_node().is_type<crop>() && static_cast<const crop_inst*>(this)->is_contiguous_subbuffer_active()) {
                GPU_DEBUG_PROFILED_STAGE_MEMALLOC_INFO("contiguous_crop_subbuffer");
                return;
            }
            const auto dep_idx = _deps[0].second;
            _max_output_layout_count[0] = _deps[0].first->_max_output_layout_count[static_cast<size_t>(dep_idx)];
            GPU_DEBUG_PROFILED_STAGE_MEMALLOC_INFO("can_be_optimized");
            // If the inst is optimized out but it executed at the previous iteration,
            // reset all output memory of users which was optimized out at the previous iteration.
            // Ex.
            // * iter0: node1(executed) -> node2(skipped) -> node3(skipped)
            // * iter1: node1(skipped)  -> node2(skipped) -> node3(executed)
            if (_outputs[0] && dep_memory_ptr(0) && !get_network().get_engine().is_the_same_buffer(dep_memory(0), output_memory(0))) {
                reset_user_output_memory(this, dep_memory_ptr(0));
            }
            return;
        }
        if (_outputs[0] && dep_memory_ptr(0) && get_network().get_engine().is_the_same_buffer(dep_memory(0), output_memory(0))) {
            if (mem_allocated()) {
                get_network().get_memory_pool().release_memory(_outputs[0].get(), get_node().get_unique_id(), id(), get_network_id());
                _mem_allocated = false;
            }
            clear_output_memory();
            // Check users recursively and if the users is can_be_optimized && runtime_skippable
            // && output_memory of user is same as current input memory,
            // then reset the users output memory too.
            // Ex.
            // * iter0: node1(skipped)  -> node2(skipped) -> node3(skipped)
            // * iter1: node1(executed) -> node2(skipped) -> node3(executed)
            reset_user_output_memory(this, dep_memory_ptr(0));
        } else {
            // when this inst was not executed at the previous iteration,
            // Reset output memory because current output memory is invalid.
            if (prev_execution_skipped) {
                if (_outputs[0]) {
                    reset_user_output_memory(this, _outputs[0]);
                }
                clear_output_memory();
            }
        }
    }

    // update layout to ensure that it respects paddings for correct allocation size
    if (_node_output_layout.data_padding.is_dynamic()) {
        auto update_padding = [](layout& orig_layout) {
            auto current_dims = orig_layout.get_padded_dims();

            std::vector<size_t> current_buf_shape;
            current_buf_shape.reserve(current_dims.size());
            std::transform(current_dims.begin(), current_dims.end(), std::back_inserter(current_buf_shape), [](const tensor::value_type& el) {
                return static_cast<size_t>(el);
            });
            orig_layout = layout(ov::PartialShape(current_buf_shape), orig_layout.data_type, orig_layout.format);
        };

        update_padding(updated_layouts[0]);

        // Update scales and zero points buffers paddings, skipping beam_table
        if (get_node().is_type<kv_cache>()) {
            for (size_t i = 2; i < updated_layouts.size(); ++i) {
                update_padding(updated_layouts[i]);
            }
        }
    }

    int32_t tmp_prealloc_count = get_prealloc_iter_num();
    for (size_t i = 0; i < actual_layouts.size(); ++i) {
        if (_outputs[i] && _outputs[i]->get_layout().data_type != actual_layouts[i].data_type) {
            const size_t new_bw = ov::element::Type(actual_layouts[i].data_type).bitwidth();
            if (_outputs[i]->get_mem_tracker() != nullptr && new_bw > 0) {
                _max_output_layout_count[i] = (_outputs[i]->get_mem_tracker()->size() * 8) / new_bw;
            } else if (new_bw > 0) {
                _max_output_layout_count[i] =
                    (_max_output_layout_count[i] * ov::element::Type(_outputs[i]->get_layout().data_type).bitwidth()) / new_bw;
            }
        }
    }
    // Small buffers are kept: when the shape alternates (e.g. LLM prefill <-> decode), reallocating them on every switch
    // costs more host time than the memory it frees. On discrete GPUs with >= 32 GiB VRAM, raise the default 32 MB
    // threshold to 512 MB so 16k prefill <-> decode transitions retain pooled activation buffers without pool churn.
    static constexpr size_t kDefaultOutputReclaimMinSize = 32ULL * 1024 * 1024;
    static constexpr size_t kLargeDiscreteGpuVramThreshold = 32ULL << 30;
    static constexpr size_t kLargeDiscreteGpuReclaimMinSize = 512ULL * 1024 * 1024;
    size_t reclaim_min_size = get_config().get_output_reclaim_min_size();
    if (reclaim_min_size == kDefaultOutputReclaimMinSize) {
        const auto& dev_info = get_network().get_engine().get_device_info();
        if (dev_info.dev_type == device_type::discrete_gpu &&
            dev_info.max_global_mem_size >= kLargeDiscreteGpuVramThreshold) {
            reclaim_min_size = kLargeDiscreteGpuReclaimMinSize;
        }
    }
    // If we allocated too large memory, reclaim the memory.
    for (size_t i = 0; i < updated_layouts.size(); ++i) {
        bool reclaim = false;
        size_t required_buffer_size = 0;
        if (get_node().is_type<kv_cache>() && i != 1) {
            // Relax reclaiming condition for kv cache
            const auto& desc = get_node().as<kv_cache>().get_primitive();
            auto prealloc_shape = updated_layouts[i].get_shape();
            const auto shape_rank = prealloc_shape.size();
            const auto seq_axis = i == 0 ? kv_cache_inst::get_sequence_axis(desc->concat_axis, shape_rank) : kv_cache_inst::get_scale_zp_sequence_axis();

            prealloc_shape[seq_axis] += tmp_prealloc_count;
            required_buffer_size = std::accumulate(prealloc_shape.begin(), prealloc_shape.end(), size_t(1), std::multiplies<size_t>());
        } else {
            required_buffer_size = (updated_layouts[i].get_linear_size());
        }
        // Bit width, not dt_sizes_in_B: that one rounds sub-byte types up to 1 byte
        const size_t max_output_bytes = (_max_output_layout_count[i] * ov::element::Type(actual_layouts[i].data_type).bitwidth() + 7) >> 3;
        const bool small_buffer = !get_node().is_type<kv_cache>() && max_output_bytes <= reclaim_min_size;
        if (required_buffer_size * 10 < _max_output_layout_count[i] && !small_buffer) {
            reclaim = true;
        }
        if (reclaim) {
            GPU_DEBUG_TRACE_DETAIL << id() << ": Updated output[" << i << "] size " << updated_layouts[i].get_linear_size()
                                   << " is much smaller than current memory size! " << _max_output_layout_count[i] << "Reset memory of output " << i
                                   << std::endl;
            _max_output_layout_count[i] = 0;
        }
    }

    // Handle runtime dynamic concat optimization
    if (get_node().is_type<concatenation>() && can_be_optimized() && _allocation_done_by_other) {
        GPU_DEBUG_PROFILED_STAGE_MEMALLOC_INFO("concat_alloc_by_other");
        return;
    }

    // binary_mul_inplace lets this FC's dst share the fused eltwise dep buffer (the post-op src1).
    // A static node binds that alias when its output is allocated; a dynamic node has to bind it here.
    if (actual_layouts.size() == 1 && get_node().get_preferred_impl_type() == impl_types::onednn) {
        auto reused_eltwmem_idx = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(get_node());
        if (reused_eltwmem_idx != -1) {
            const auto [eltw_dep_node, eltw_dep_port] = get_node().get_dependency_with_port(reused_eltwmem_idx);
            const auto& eltw_inst = get_network().get_primitive(eltw_dep_node->id());
            auto eltw_mem = eltw_inst->output_memory_ptr(static_cast<size_t>(eltw_dep_port));
            if (eltw_mem && eltw_mem->get_mem_tracker() &&
                eltw_mem->get_mem_tracker()->size() >= updated_layouts[0].get_linear_size() * dt_sizes_in_B[0]) {
                if (_outputs[0]) {
                    get_network().get_memory_pool().release_memory(_outputs[0].get(), get_node().get_unique_id(), id(), get_network_id());
                }
                _outputs[0] = eltw_mem->get_engine()->reinterpret_buffer(*eltw_mem, updated_layouts[0]);
                _max_output_layout_count[0] = eltw_mem->get_mem_tracker()->size() / dt_sizes_in_B[0];
                return;
            }
        }
    }

    // allocate_output() params of the nodes that don't use fake_aligned_params, built on the first allocation
    std::optional<kernel_impl_params> alloc_params;
    for (size_t i = 0; i < actual_layouts.size(); ++i) {
        bool can_reuse_buffer = (_outputs[i] && updated_layouts[i].get_linear_size() <= _max_output_layout_count[i]);
        std::pair<bool, ov::Shape> prealloc_info;
        if (get_node().is_type<kv_cache>() && i != 1) {
            const auto& desc = get_node().as<kv_cache>().get_primitive();
            const auto shape_rank = updated_layouts[i].get_shape().size();
            const int32_t seq_axis =
                static_cast<int32_t>(i == 0 ? kv_cache_inst::get_sequence_axis(desc->concat_axis, shape_rank) : kv_cache_inst::get_scale_zp_sequence_axis());

            prealloc_info = sp.predict_preallocation_shape(id(), updated_layouts[i], false, i, tmp_prealloc_count, seq_axis);
        } else {
            prealloc_info = sp.predict_preallocation_shape(id(), updated_layouts[i], can_reuse_buffer, i, tmp_prealloc_count);
        }
        if (prealloc_info.first && sp.can_preallocate(ov::shape_size(prealloc_info.second) * (dt_sizes_in_B[i]))) {
            updated_output_layouts[i] = updated_layouts[i].clone_with_other_shape(prealloc_info.second);
        }
        if (updated_output_layouts[i].get_linear_size() < updated_layouts[i].get_linear_size()) {
            updated_output_layouts[i] = updated_layouts[i];
        }

        // Check for external output memory block (zero-copy dynamic output path).
        // When registered by the infer request, the block owns USM host memory that the
        // GPU kernel writes into directly, avoiding an extra GPU->Host copy after execution.
        if (is_output()) {
            auto* ext_block = get_network().get_output_memory_block(id());
            if (ext_block) {
                ext_block->resize(updated_output_layouts[i]);
                _outputs[i] = get_network().get_engine().reinterpret_buffer(*ext_block->memory(), actual_layouts[i]);
                _max_output_layout_count[i] = ext_block->memory()->get_mem_tracker()->size() / cldnn::data_type_traits::size_of(actual_layouts[i].data_type);
                GPU_DEBUG_TRACE_DETAIL << id() << ": ext output memory block for output[" << i << "] - " << actual_layouts[i].get_linear_size() << "/"
                                       << _max_output_layout_count[i] << std::endl;
                GPU_DEBUG_PROFILED_STAGE_MEMALLOC_INFO("ext_output_block");
                continue;
            }
        }

        if (can_reuse_buffer) {
            GPU_DEBUG_TRACE_DETAIL << id() << ": reuse previously allocated output buffer[" << i << "] - " << actual_layouts[i].get_linear_size() << "/"
                                   << _max_output_layout_count[i] << std::endl;
            if (get_node().is_type<kv_cache>() && i != 1) {
                // kv_cache has already assigned memory.
                // No need to reinterpret output memory but need to update padding
                const auto& desc = get_node().as<kv_cache>().get_primitive();
                auto& present_layout = _impl_params->output_layouts[i];
                const auto present_layout_rank = present_layout.get_partial_shape().size();
                const auto sequence_axis =
                    i == 0 ? kv_cache_inst::get_sequence_axis(desc->concat_axis, present_layout_rank) : kv_cache_inst::get_scale_zp_sequence_axis();

                auto max_pad =
                    kv_cache_inst::get_max_pad(present_layout, _max_output_layout_count[i], sequence_axis, i == 0 ? "present_layout" : "present_scales_layout");
                kv_cache_inst::update_pad(present_layout, max_pad, sequence_axis);
                GPU_DEBUG_TRACE_DETAIL << i << ". " << _impl_params->output_layouts[i].to_string() << std::endl;
                set_flag(ExecutionFlags::SHAPE_CHANGED);
            } else {
                _outputs[i] = get_network().get_engine().reinterpret_buffer(*_outputs[i], actual_layouts[i]);
            }
            GPU_DEBUG_PROFILED_STAGE_MEMALLOC_INFO("reuse_buffer");
        } else {
            GPU_DEBUG_TRACE_DETAIL << id() << ": realloc output memory. " << std::endl;
            GPU_DEBUG_TRACE_DETAIL << " outputs[" << i << "] " << get_node().id() << " Current buffer_size=" << _max_output_layout_count[i]
                                   << " Requested buffer_size=" << updated_layouts[i].get_linear_size() << std::endl;
            if (!use_fake_aligned_params && !alloc_params) {
                alloc_params = *_impl_params;
            }
            // allocate_output() sizes the buffer from these params, so they must carry the edited layouts
            auto& output_alloc_params = use_fake_aligned_params ? fake_aligned_params : *alloc_params;
            output_alloc_params.output_layouts = updated_output_layouts;
            clear_realloc_outputs_lru();
            _outputs[i] = allocate_output(get_network().get_engine(),
                                          get_network().get_memory_pool(),
                                          *_node,
                                          output_alloc_params,
                                          _runtime_memory_dependencies,
                                          get_network_id(),
                                          get_network().is_internal(),
                                          i,
                                          false /* reset */,
                                          is_output_buffer(this, true),
                                          output_memory_ptr(i).get(),
                                          true);
            _max_output_layout_count[i] = updated_output_layouts[i].get_linear_size();
            set_flag(ExecutionFlags::MEMORY_CHANGED);
            GPU_DEBUG_CODE(std::string memalloc_info);
            GPU_DEBUG_CODE(memalloc_info +=
                           (((_outputs.size() > 1) ? ("o" + to_string(i) + ":") : "") + (_outputs[i]->from_memory_pool ? "from_pool" : "new_alloc"));)
            GPU_DEBUG_PROFILED_STAGE_MEMALLOC_INFO(memalloc_info);
        }
    }

    // Set variable memory same as output memory
    if (get_node().is_type<kv_cache>()) {
        const auto& desc = get_node().as<kv_cache>().get_primitive();
        auto& variable = get_network().get_variable(desc->variable_info.variable_id);
        auto present_layout = _impl_params->output_layouts[0];
        auto present_layout_rank = present_layout.get_partial_shape().size();
        const auto sequence_axis = kv_cache_inst::get_sequence_axis(desc->concat_axis, present_layout_rank);
        GPU_DEBUG_TRACE_DETAIL << id() << " is kv_cache => set the variable with newly allocated output memory" << std::endl;
        bool axis_is_outer_most = true;
        for (auto dim = 0; dim < sequence_axis; ++dim) {
            if (present_layout.get_shape()[dim] > 1) {
                axis_is_outer_most = false;
                break;
            }
        }
        if (static_cast<int>(present_layout.data_padding._dynamic_dims_mask[sequence_axis]) == 1) {
            // Apply padding of variable to make it be optimized in the next iteration
            auto max_pad = kv_cache_inst::get_max_pad(present_layout, _max_output_layout_count[0], sequence_axis, "present_layout");
            if (max_pad > 0) {
                if (auto* compressed_cache_variable = dynamic_cast<ov::intel_gpu::VariableStateIndirectKVCacheCompressed*>(&variable)) {
                    auto present_scales_layout = _impl_params->output_layouts[2];
                    const auto sequence_axis = kv_cache_inst::get_scale_zp_sequence_axis();

                    // In case of compressed KV-cache, calling update_impl for each iteration
                    // because of scales layout [batch, num_heads, seq_len, head_size], which requires proper
                    // dynamic padding updates
                    axis_is_outer_most = false;
                    kv_cache_inst::update_pad(present_scales_layout, max_pad, sequence_axis);

                    _impl_params->output_layouts[2] = present_scales_layout;
                    compressed_cache_variable->get_compression_scale_state()->set_memory(_outputs[2], present_scales_layout);
                    if (compressed_cache_variable->has_zp_state()) {
                        auto present_zp_layout = present_scales_layout;
                        present_zp_layout.data_type = _impl_params->output_layouts[3].data_type;

                        _impl_params->output_layouts[3] = present_zp_layout;
                        compressed_cache_variable->get_compression_zp_state()->set_memory(_outputs[3], present_zp_layout);
                    }
                }

                kv_cache_inst::update_pad(present_layout, max_pad, sequence_axis);
                if (!axis_is_outer_most) {
                    GPU_DEBUG_TRACE_DETAIL << id() << ": Update impl with new output padding" << std::endl;
                    set_flag(ExecutionFlags::SHAPE_CHANGED);
                    _impl_params->output_layouts[0] = present_layout;
                    update_impl(use_async_compilation());
                }
                GPU_DEBUG_TRACE_DETAIL << id() << ": Update variable " << variable.get_name()
                                       << "'s memory with allocated kv cache output: " << present_layout.to_short_string() << " is_set  = " << variable.is_set()
                                       << std::endl;
                variable.set_memory(_outputs[0], present_layout);
                _impl_params->_can_be_optimized = true;
                // No need to copy, still it can be optimized
                GPU_DEBUG_TRACE_DETAIL << id() << ": Set can_be_optimized = true " << std::endl;
            } else {
                GPU_DEBUG_TRACE_DETAIL << id() << ": Update variable " << variable.get_name()
                                       << "'s layout with allocated kv cache output: " << present_layout.to_short_string()
                                       << " (is_set  = " << variable.is_set() << ") " << std::endl;
                variable.set_memory(_outputs[0], present_layout);

                if (auto* compressed_cache_variable = dynamic_cast<ov::intel_gpu::VariableStateIndirectKVCacheCompressed*>(&variable)) {
                    auto present_scales_layout = _impl_params->output_layouts[2];

                    compressed_cache_variable->get_compression_scale_state()->set_memory(_outputs[2], present_scales_layout);
                    if (compressed_cache_variable->has_zp_state()) {
                        auto present_zp_layout = present_scales_layout;
                        present_zp_layout.data_type = _impl_params->output_layouts[3].data_type;
                        compressed_cache_variable->get_compression_zp_state()->set_memory(_outputs[3], present_zp_layout);
                    }
                }
            }
        } else {
            GPU_DEBUG_TRACE_DETAIL << id() << ": Update variable " << variable.get_name()
                                   << "'s layout with allocated kv cache output: " << present_layout.to_short_string() << " (is_set  = " << variable.is_set()
                                   << ") " << std::endl;
            variable.set_layout(present_layout);

            if (auto* compressed_cache_variable = dynamic_cast<ov::intel_gpu::VariableStateIndirectKVCacheCompressed*>(&variable)) {
                auto present_scales_layout = _impl_params->output_layouts[2];

                compressed_cache_variable->get_compression_scale_state()->set_layout(present_scales_layout);
                if (compressed_cache_variable->has_zp_state()) {
                    auto present_zp_layout = present_scales_layout;
                    present_zp_layout.data_type = _impl_params->output_layouts[3].data_type;
                    compressed_cache_variable->get_compression_zp_state()->set_layout(present_zp_layout);
                }
            }
        }
    }

    _mem_allocated = true;

    if (_can_use_realloc_outputs_cache && !prev_execution_skipped && !can_be_optimized() && !_remote_permute_output_alias) {
        const size_t n_out = _outputs.size();
        bool can_store = (n_out > 0) && (n_out == updated_layouts.size()) && (n_out == actual_layouts.size());
        for (size_t i = 0; can_store && i < n_out; ++i) {
            if (!_outputs[i] || !_outputs[i]->get_mem_tracker() || !_outputs[i]->buffer_ptr()) {
                can_store = false;
            }
        }
        if (can_store) {
            size_t target_slot = 0;
            uint64_t min_tick = UINT64_MAX;
            for (size_t s = 0; s < kReallocOutputsCacheCapacity; ++s) {
                if (!_realloc_outputs_lru[s].valid) {
                    target_slot = s;
                    break;
                }
                if (fast_layouts_equal(_realloc_outputs_lru[s].output_layouts_key, _impl_params->output_layouts)) {
                    target_slot = s;
                    break;
                }
                if (_realloc_outputs_lru[s].lru_tick < min_tick) {
                    min_tick = _realloc_outputs_lru[s].lru_tick;
                    target_slot = s;
                }
            }

            auto& entry = _realloc_outputs_lru[target_slot];
            entry.valid = true;
            entry.output_layouts_key = _impl_params->output_layouts;
            entry.fc_self_req_dep0_count = 0;
            entry.fc_self_rolled_back = false;
            if (use_fake_aligned_params && !_impl_params->input_layouts.empty()) {
                entry.fc_self_in0_layout = _impl_params->input_layouts[0];
                if (!get_node().is_output()) {
                    const auto& dev_info = get_network().get_engine().get_device_info();
                    if ((dev_info.supports_immad && dev_info.dev_type == device_type::integrated_gpu) || dev_info.gfx_ver.major >= 20) {
                        if (_active_inst_impl_slot >= 0 && _inst_impl_lru[static_cast<size_t>(_active_inst_impl_slot)].valid) {
                            entry.fc_self_req_dep0_count = _inst_impl_lru[static_cast<size_t>(_active_inst_impl_slot)].fc_required_dep0_count;
                        } else {
                            auto fa_p = get_node().type()->get_fake_aligned_params(*_impl_params);
                            entry.fc_self_req_dep0_count = fast_static_count(fa_p.input_layouts[0]);
                        }
                        entry.fc_self_rolled_back = !dependencies().empty() && dep_memory(0).get_layout().is_static() &&
                                                    (fast_static_count(dep_memory(0).get_layout()) < entry.fc_self_req_dep0_count);
                    }
                }
            }
            entry.fc_outer_dep_layouts.resize(_fc_outer_deps_for_realloc_cache.size());
            for (size_t k = 0; k < _fc_outer_deps_for_realloc_cache.size(); ++k) {
                const auto* dep_inst = _fc_outer_deps_for_realloc_cache[k].first;
                const auto dep_port = static_cast<size_t>(_fc_outer_deps_for_realloc_cache[k].second);
                entry.fc_outer_dep_layouts[k] = dep_inst->_impl_params->get_output_layout(dep_port);
            }
            entry.required_counts.resize(n_out);
            entry.actual_bitwidths.resize(n_out);
            entry.trackers.resize(n_out);
            entry.raw_ptrs.resize(n_out);
            entry.reinterpreted_outputs.resize(n_out);
            auto& engine = get_network().get_engine();
            for (size_t i = 0; i < n_out; ++i) {
                entry.required_counts[i] = updated_layouts[i].get_linear_size();
                entry.actual_bitwidths[i] = ov::element::Type(actual_layouts[i].data_type).bitwidth();
                entry.trackers[i] = _outputs[i]->get_mem_tracker();
                entry.raw_ptrs[i] = _outputs[i]->buffer_ptr();
                entry.reinterpreted_outputs[i] = fast_layout_equal(_outputs[i]->get_layout(), actual_layouts[i])
                                                     ? _outputs[i]
                                                     : engine.reinterpret_buffer(*_outputs[i], actual_layouts[i]);
            }
            entry.lru_tick = ++_realloc_outputs_lru_clock;
        }
    }
}

void primitive_inst::realloc_if_needed(bool prev_execution_skipped) {
    realloc_outputs(prev_execution_skipped);
    realloc_intermediates();
}

bool primitive_inst::use_async_compilation() {
    GPU_DEBUG_IF(get_config().get_disable_async_compilation()) {
        return false;
    }

    bool compile_fc_impls = get_node().is_type<fully_connected>();
    if (compile_fc_impls) {
        const auto& fc_node = get_node().as<fully_connected>();
        if (fc_node.get_primitive()->compressed_weights) {
            auto weights_dt = fc_node.weights().get_output_layout().data_type;
            auto input_shape = _impl_params->get_input_layout().get_shape();
            auto batch_size = std::accumulate(input_shape.begin(), input_shape.end() - 1, size_t{1}, std::multiplies<size_t>());

            // Disable async compilation for all int4 FC, except in the case of batch_size == 1
            if (one_of(weights_dt, {data_types::i4, data_types::u4}) && batch_size != 1) {
                compile_fc_impls = false;
            }
            // The TernOCL shape-agnostic impl already runs the right kernel for every M. Other u2 impls keep async compilation.
            if (weights_dt == data_types::u2 && get_node().get_selected_impl() != nullptr &&
                get_node().get_selected_impl()->get_kernel_name() == "ternocl_int2") {
                compile_fc_impls = false;
            }
        } else {
            auto input_dt = fc_node.input().get_output_layout().data_type;
            auto weights_dt = fc_node.weights().get_output_layout().data_type;
            auto output_dt = fc_node.input().get_output_layout().data_type;
            // Disable async compilation for int8 quantize FC
            if (one_of(weights_dt, {data_types::i8, data_types::u8}) &&
                (one_of(input_dt, {data_types::i8, data_types::u8}) || one_of(output_dt, {data_types::i8, data_types::u8}))) {
                compile_fc_impls = false;
            }
        }
    }

    bool compile_gemm_impls = get_node().is_type<gemm>();
    if (compile_gemm_impls) {
        // Do not async-compile if opt_gemm is chosen for iGPU
        // Do async-compile if it is to be executed from onednn
        compile_gemm_impls =
            (get_node().get_selected_impl() != nullptr) && get_node().get_selected_impl()->get_kernel_name().find("gemm_ref") != std::string::npos;
        compile_gemm_impls |=
            _impls_factory->has(impl_types::onednn) && (get_node().get_selected_impl() != nullptr) && !get_node().get_selected_impl()->is_onednn();
    }

    bool compile_conv_impls = get_node().is_type<convolution>();
    if (compile_conv_impls) {
        compile_conv_impls =
            !_impls_factory->has(impl_types::onednn) && (get_node().get_selected_impl() != nullptr) && !get_node().get_selected_impl()->is_onednn();
    }

    // Shape-agnostic simple_ref concat is slow; compile a static oneDNN impl for this supported case.
    bool compile_concat_impls = false;
    const auto& node = get_node();
    if (node.is_type<concatenation>() && !can_be_optimized() && !node.is_runtime_skippable() && !node.is_in_shape_of_subgraph() &&
        _impls_factory->has(impl_types::onednn) && node.get_selected_impl() != nullptr && node.get_selected_impl()->is_dynamic() &&
        node.get_selected_impl()->get_kernel_name().find("concatenation_gpu_simple_ref") != std::string::npos &&
        node.as<concatenation>().get_primitive()->axis == 1) {
        const auto concat_output_type = node.get_output_layout().data_type;
        const auto eligible_layout = [concat_output_type](const layout& candidate_layout) {
            const auto& shape = candidate_layout.get_partial_shape();
            const bool has_matching_int8_type = (concat_output_type == data_types::i8 || concat_output_type == data_types::u8) &&
                                               candidate_layout.data_type == concat_output_type;
            const bool is_planar_bfyx = candidate_layout.format == format::bfyx;
            const bool has_static_non_batch_dims = shape.rank().is_static() && shape.size() == 4 &&
                                                   shape[1].is_static() && shape[2].is_static() && shape[3].is_static();
            const bool has_no_padding = !candidate_layout.data_padding && !candidate_layout.data_padding.is_dynamic();
            return has_matching_int8_type && is_planar_bfyx && has_static_non_batch_dims && has_no_padding;
        };
        compile_concat_impls = eligible_layout(node.get_output_layout()) && eligible_layout(_impl_params->get_output_layout());
        for (size_t i = 0; i < _impl_params->input_layouts.size() && compile_concat_impls; ++i) {
            compile_concat_impls = eligible_layout(node.get_input_layout(i)) && eligible_layout(_impl_params->get_input_layout(i));
        }
    }

    return (compile_conv_impls || compile_fc_impls || compile_gemm_impls || compile_concat_impls ||
            (get_node().is_type<softmax>() && (get_node().get_selected_impl() != nullptr) &&
             get_node().get_selected_impl()->get_kernel_name().find("softmax_gpu_ref") != std::string::npos));
}

void primitive_inst::fill_shape_info_data(const layout& runtime_layout, const layout& node_layout, int32_t* shape_info_ptr, size_t& offset) {
    if (node_layout.is_static()) {
        GPU_DEBUG_TRACE_DETAIL << "tensor is static. Skipping" << std::endl;
        return;
    }
    const auto& pshape = runtime_layout.get_partial_shape();
    auto shape_info_fmt = format::get_default_format(layout::max_rank());
    auto shape_with_max_rank = layout::transform(pshape, format::get_default_format(pshape.size()), shape_info_fmt).to_shape();
    for (size_t j = 0; j < shape_with_max_rank.size(); ++j) {
        GPU_DEBUG_TRACE_DETAIL << " shape_info[" << offset << "] = " << shape_with_max_rank[j] << std::endl;
        shape_info_ptr[offset++] = static_cast<int32_t>(shape_with_max_rank[j]);
    }
    const auto& dynamic_pad = node_layout.data_padding._dynamic_dims_mask;
    const auto& data_padding = runtime_layout.data_padding;
    const auto& lower_pads = data_padding._lower_size;
    const auto& upper_pads = data_padding._upper_size;
    for (size_t j = 0; j < shape_with_max_rank.size(); ++j) {
        if (static_cast<int>(dynamic_pad[j]) == 1) {
            GPU_DEBUG_TRACE_DETAIL << " shape_info[" << offset << "] = " << lower_pads[j] << "(pad_before for " << j << "-th dim)" << std::endl;
            shape_info_ptr[offset++] = static_cast<int32_t>(lower_pads[j]);  // pad_before
            GPU_DEBUG_TRACE_DETAIL << " shape_info[" << offset << "] = " << upper_pads[j] << "(pad_after for " << j << "-th dim)" << std::endl;
            shape_info_ptr[offset++] = static_cast<int32_t>(upper_pads[j]);  // pad_after
        }
    }
}

void primitive_inst::set_shape_info_memory(memory::ptr addr, memory::ptr staging_addr) {
    _shape_info_device_slots.fill(nullptr);
    _shape_info_device_slots[0] = addr;
    _shape_info_memory = std::move(addr);
    _shape_info_staging_memory = std::move(staging_addr);
    reset_shape_info_slots();
}

void primitive_inst::set_shape_info_memory(const std::array<memory::ptr, kShapeInfoDeviceSlots>& dev_slots,
                                           memory::ptr staging_addr) {
    _shape_info_device_slots = dev_slots;
    _shape_info_memory = _shape_info_device_slots[0];
    _shape_info_staging_memory = std::move(staging_addr);
    reset_shape_info_slots();
}

void primitive_inst::allocate_shape_info_memory() {
    const int64_t shape_elements = get_node().get_total_shape_info_size();
    auto& engine = get_network().get_engine();
    auto& stream = get_network().get_stream();
    _shape_info_device_slots.fill(nullptr);
    reset_shape_info_slots();

    if (shape_elements > 0 && should_stage_shape_info_to_device(engine, stream)) {
        const int64_t slot_elems = align_to(shape_elements, kShapeInfoElementAlignment);
        const size_t slot_byte_stride = static_cast<size_t>(slot_elems) * sizeof(int32_t);
        auto backing_dev = engine.allocate_memory(
            layout{{slot_elems * static_cast<int64_t>(kShapeInfoDeviceSlots)}, data_types::i32, format::bfyx},
            allocation_type::usm_device,
            false);
        for (size_t s = 0; s < kShapeInfoDeviceSlots; ++s) {
            _shape_info_device_slots[s] = engine.create_subbuffer(
                *backing_dev,
                layout{{shape_elements}, data_types::i32, format::bfyx},
                s * slot_byte_stride);
        }
        _shape_info_memory = _shape_info_device_slots[0];
        _shape_info_staging_memory = engine.allocate_memory(
            layout{{shape_elements * static_cast<int64_t>(kShapeInfoStagingSlots)}, data_types::i32, format::bfyx},
            allocation_type::usm_host,
            false);
    } else {
        _shape_info_memory = engine.allocate_memory(layout{{shape_elements}, data_types::i32, format::bfyx}, false);
        _shape_info_device_slots[0] = _shape_info_memory;
        _shape_info_staging_memory = nullptr;
    }
}

void primitive_inst::update_shape_info_tensor(const kernel_impl_params& params) {
    write_shape_info_with([&](int32_t* shape_info_ptr) {
        size_t offset = 0;
        for (size_t i = 0; i < get_node().get_dependencies().size(); i++) {
            GPU_DEBUG_TRACE_DETAIL << id() << " : update shape_info for input[" << i << "]" << std::endl;
            const auto& node_in_lay = get_node().get_input_layout(i);
            const auto& runtime_in_lay = params.input_layouts[i];
            fill_shape_info_data(runtime_in_lay, node_in_lay, shape_info_ptr, offset);
        }
        for (size_t i = 0; i < get_node().get_output_layouts().size(); i++) {
            GPU_DEBUG_TRACE_DETAIL << id() << " : update shape_info for output[" << i << "]" << std::endl;
            const auto& node_out_lay = get_node().get_output_layout(i);
            const auto& runtime_out_lay = params.output_layouts[i];
            fill_shape_info_data(runtime_out_lay, node_out_lay, shape_info_ptr, offset);
        }
    });
}

void primitive_inst::update_impl(bool use_async_compilation) {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("update_impl: " + id()));
    GPU_DEBUG_PROFILED_STAGE(instrumentation::pipeline_stage::update_implementation);
    GPU_DEBUG_CODE(auto prev_impl_str = _impl != nullptr ? _impl->get_kernel_name() : "nullptr");

    // no need to update impl for optimized out primitive
    if (_impl != nullptr && can_be_optimized()) {
        GPU_DEBUG_TRACE_DETAIL << id() << " Skip impl update: primitive is optimized out" << std::endl;
        set_flag(ExecutionFlags::IMPL_CHANGED, get_flag(ExecutionFlags::SHAPE_CHANGED));
        return;
    }

    // Assume that we have already picked optimal impl
    if (!get_flag(ExecutionFlags::SHAPE_CHANGED) && _impl && _impl->is_dynamic() && !use_async_compilation) {
        GPU_DEBUG_TRACE_DETAIL << id() << " Skip impl update: shape not changed, optimal static impl is used" << std::endl;
        unset_flag(ExecutionFlags::IMPL_CHANGED);
        return;
    }

    if (get_node().is_type<data>() || (get_node().is_type<mutable_data>() && get_node().get_dependencies().empty())) {
        set_flag(ExecutionFlags::IMPL_CHANGED);
        return;
    }

    const bool non_const_weights = _has_non_constant_weights;
    optional_layout dyn_weights_layout;
    if (non_const_weights) {
        const auto weights_idx = get_node().get_primitive()->input.size();
        dyn_weights_layout = optional_layout(dep_memory_ptr(weights_idx)->get_layout());
    }

    const bool use_dyn_deps = can_use_dynamic_dep_layouts(_impl_params->input_layouts);
    int32_t matching_slot = -1;
    for (size_t s = 0; s < kInstImplLruCapacity; ++s) {
        auto& entry = _inst_impl_lru[s];
        if (!entry.valid || entry.indexed_inputs != use_dyn_deps) {
            continue;
        }
        const bool inputs_match = use_dyn_deps
                                      ? fast_indexed_layouts_equal(entry.input_layouts, _impl_params->input_layouts, _dynamic_dep_indices)
                                      : fast_layouts_equal(entry.input_layouts, _impl_params->input_layouts);
        if (!inputs_match ||
            !fast_layouts_equal(entry.output_layouts, _impl_params->output_layouts) ||
            entry.dynamic_weights_layout != dyn_weights_layout) {
            continue;
        }
        if (entry.fc_required_dep0_count > 0) {
            const bool fc_would_rollback = !dependencies().empty() &&
                                           dep_memory(0).get_layout().is_static() &&
                                           (fast_static_count(dep_memory(0).get_layout()) < entry.fc_required_dep0_count);
            if (fc_would_rollback != entry.fc_rolled_back) {
                continue;
            }
        }
        matching_slot = static_cast<int32_t>(s);
        break;
    }

    if (matching_slot >= 0 && _inst_impl_lru[static_cast<size_t>(matching_slot)].is_final) {
        auto& entry = _inst_impl_lru[static_cast<size_t>(matching_slot)];
        entry.lru_tick = ++_inst_impl_lru_clock;
        _active_inst_impl_slot = matching_slot;
        auto prev_impl = _impl;
        _impl = entry.impl;
#ifdef ENABLE_ONEDNN_FOR_GPU
        if (_impl && _impl->is_onednn()) {
            _impl_params->attrs_onednn = entry.attrs_onednn;
            _impl_params->fused_desc_onednn = entry.fused_desc_onednn;
        }
#endif
        if (_impl && _impl->is_dynamic() && get_flag(ExecutionFlags::SHAPE_CHANGED)) {
            _impl->update(*this, *_impl_params);
        }
        set_flag(ExecutionFlags::IMPL_CHANGED, prev_impl != _impl);
        GPU_DEBUG_PROFILED_STAGE_CACHE_HIT(true);
        GPU_DEBUG_TRACE_DETAIL << id() << " impl LRU hit: was: " << prev_impl_str << " now: " << _impl->get_kernel_name() << std::endl;
        return;
    }

    if (_can_cache_output_layouts && !_all_shape_infer_deps_const) {
        collect_and_sync_shape_infer_memory_deps();
    }

    auto prev_impl = _impl;
    auto new_impl = _impls_factory->get_primitive_impl_for_params(*this, *_impl_params, use_async_compilation);

    if (matching_slot >= 0 && new_impl == _inst_impl_lru[static_cast<size_t>(matching_slot)].impl) {
        auto& entry = _inst_impl_lru[static_cast<size_t>(matching_slot)];
        entry.lru_tick = ++_inst_impl_lru_clock;
        entry.is_final = !new_impl || !new_impl->is_dynamic() || !use_async_compilation;
        _active_inst_impl_slot = matching_slot;
        _impl = std::move(new_impl);
        set_flag(ExecutionFlags::IMPL_CHANGED, prev_impl != _impl);
        GPU_DEBUG_TRACE_DETAIL << id() << " impl update (pending async): was: " << prev_impl_str << " now: " << _impl->get_kernel_name() << std::endl;
        return;
    }

    size_t target_slot = 0;
    if (matching_slot >= 0) {
        target_slot = static_cast<size_t>(matching_slot);
    } else {
        uint64_t min_tick = UINT64_MAX;
        for (size_t s = 0; s < kInstImplLruCapacity; ++s) {
            if (!_inst_impl_lru[s].valid) {
                target_slot = s;
                break;
            }
            if (_inst_impl_lru[s].lru_tick < min_tick) {
                min_tick = _inst_impl_lru[s].lru_tick;
                target_slot = s;
            }
        }
    }

    size_t fc_req_count = 0;
    bool fc_rb = false;
    const auto& dev_info = get_network().get_engine().get_device_info();
    if (!get_node().is_output() && get_node().is_type<fully_connected>() &&
        !_impl_params->input_layouts.empty() && _impl_params->input_layouts[0].is_static() &&
        ((dev_info.supports_immad && dev_info.dev_type == device_type::integrated_gpu) || dev_info.gfx_ver.major >= 20)) {
        auto fa_params = get_node().type()->get_fake_aligned_params(*_impl_params);
        fc_req_count = fast_static_count(fa_params.input_layouts[0]);
        fc_rb = !dependencies().empty() && dep_memory(0).get_layout().is_static() &&
                (fast_static_count(dep_memory(0).get_layout()) < fc_req_count);
    }

    auto& entry = _inst_impl_lru[target_slot];
    entry.valid = true;
    entry.indexed_inputs = use_dyn_deps;
    if (use_dyn_deps) {
        entry.input_layouts.resize(_dynamic_dep_indices.size());
        for (size_t k = 0; k < _dynamic_dep_indices.size(); ++k) {
            entry.input_layouts[k] = _impl_params->input_layouts[_dynamic_dep_indices[k]];
        }
    } else {
        entry.input_layouts = _impl_params->input_layouts;
    }
    entry.output_layouts = _impl_params->output_layouts;
    entry.dynamic_weights_layout = std::move(dyn_weights_layout);
    entry.fc_required_dep0_count = fc_req_count;
    entry.fc_rolled_back = fc_rb;
    entry.impl = new_impl;
#ifdef ENABLE_ONEDNN_FOR_GPU
    if (new_impl && new_impl->is_onednn()) {
        entry.attrs_onednn = _impl_params->attrs_onednn;
        entry.fused_desc_onednn = _impl_params->fused_desc_onednn;
    } else {
        entry.attrs_onednn.reset();
        entry.fused_desc_onednn.clear();
    }
#endif
    entry.cached_weights_layout.reset();
    entry.cached_weights_mem.reset();
    entry.is_final = !new_impl || !new_impl->is_dynamic() || !use_async_compilation;
    entry.lru_tick = ++_inst_impl_lru_clock;

    _active_inst_impl_slot = static_cast<int32_t>(target_slot);
    _impl = std::move(new_impl);
    GPU_DEBUG_TRACE_DETAIL << id() << " impl update: was: " << prev_impl_str << " now: " << _impl->get_kernel_name() << std::endl;
    set_flag(ExecutionFlags::IMPL_CHANGED, prev_impl != _impl);
}

bool primitive_inst::can_skip_runtime_in_place_crop_update(const primitive_inst& crop_inst) const {
    GPU_DEBUG_IF(get_config().get_disable_runtime_buffer_fusing()) {
        return false;
    }
    if (get_flag(ExecutionFlags::SHAPE_CHANGED) || get_flag(ExecutionFlags::IMPL_CHANGED)) {
        return false;
    }
    if (get_node().is_type<kv_cache>() || get_node().is_type<read_value>()) {
        return false;
    }
    if (crop_inst._deps.empty() || crop_inst._deps[0].first != this) {
        return false;
    }

    auto has_unchanged_shape_infer_deps = [](const primitive_inst& inst) {
        const auto& node = inst.get_node();
        for (auto dep_id : node.get_shape_infer_dependencies()) {
            if (dep_id < node.get_dependencies().size() && !node.is_fused_dep(dep_id) && node.get_dependency(dep_id).is_type<data>()) {
                continue;
            }
            if (dep_id >= inst._deps.size()) {
                continue;
            }
            const auto* dep_inst = inst._deps[dep_id].first;
            const auto& dep_node = dep_inst->get_node();
            const bool dep_is_cpu = dep_node.get_selected_impl() ? dep_node.get_selected_impl()->is_cpu()
                                                                 : dep_node.get_preferred_impl_type() == impl_types::cpu;
            if (dep_node.is_in_shape_of_subgraph() && dep_is_cpu && !dep_inst->get_flag(ExecutionFlags::SHAPE_CHANGED)) {
                bool can_skip = true;
                for (const auto* so_inst : dep_inst->_dependant_shape_of_insts) {
                    if (so_inst->get_flag(ExecutionFlags::SHAPE_CHANGED)) {
                        can_skip = false;
                        break;
                    }
                }
                if (can_skip) {
                    continue;
                }
            }
            return false;
        }
        return true;
    };

    if (!crop_inst._impl_params->get_output_layout().is_static() ||
        crop_inst.get_node().is_in_shape_of_subgraph() ||
        crop_inst.get_node().get_primitive()->is_shape_of_subgraph_root) {
        return false;
    }
    for (size_t i = 0; i < crop_inst._deps.size(); ++i) {
        const auto* dep_inst = crop_inst._deps[i].first;
        const auto dep_port = static_cast<size_t>(crop_inst._deps[i].second);
        if (dep_inst->get_flag(ExecutionFlags::SHAPE_CHANGED) ||
            crop_inst._impl_params->get_input_layout(i) != dep_inst->_impl_params->get_output_layout(dep_port)) {
            return false;
        }
    }
    if (!has_unchanged_shape_infer_deps(crop_inst)) {
        return false;
    }

    const auto& crop_users = crop_inst.get_user_insts();
    if (crop_users.size() == 1 && crop_users.front()->get_node().is_type<reshape>()) {
        const auto* r = crop_users.front();
        if (!r->_impl_params->get_output_layout().is_static() ||
            r->get_node().is_in_shape_of_subgraph() ||
            r->get_node().get_primitive()->is_shape_of_subgraph_root) {
            return false;
        }
        if (r->_deps.empty() || r->_deps[0].first != &crop_inst) {
            return false;
        }
        for (size_t i = 1; i < r->_deps.size(); ++i) {
            const auto* dep_inst = r->_deps[i].first;
            const auto dep_port = static_cast<size_t>(r->_deps[i].second);
            if (dep_inst->get_flag(ExecutionFlags::SHAPE_CHANGED) ||
                r->_impl_params->get_input_layout(i) != dep_inst->_impl_params->get_output_layout(dep_port)) {
                return false;
            }
        }
        if (!has_unchanged_shape_infer_deps(*r)) {
            return false;
        }
    }

    return true;
}

void primitive_inst::update_paddings() {
    auto reset_pad = [](kernel_impl_params& params, const program_node* node, size_t idx = 0) {
        params.output_layouts[idx].data_padding = node->get_output_layout(idx).data_padding;
    };
    if (get_node().is_type<read_value>() || get_node().is_type<kv_cache>()) {
        auto variable_id = get_node().is_type<read_value>() ? (get_node().as<read_value>().get_primitive()->variable_id)
                                                            : (get_node().as<kv_cache>().get_primitive()->variable_info.variable_id);
        auto& variable = get_network().get_variable(variable_id);
        // Reset paddings for read_value and users with dynamic pad when variable is reset
        // to avoid wrong pad used for some nodes due to pad propagation logic (which uses previous iter pad values)
        if (!variable.is_set()) {
            primitive_inst* inst = this;
            while (inst) {
                reset_pad(*inst->_impl_params, inst->_node);
                inst->_active_output_layouts_slot = -1;
                if (inst == this) {
                    if (auto* compressed_cache_variable = dynamic_cast<ov::intel_gpu::VariableStateIndirectKVCacheCompressed*>(&variable)) {
                        const size_t scale_idx = get_node().is_type<read_value>() ? 1 : 2;
                        reset_pad(*inst->_impl_params, inst->_node, scale_idx);
                        if (compressed_cache_variable->has_zp_state()) {
                            reset_pad(*inst->_impl_params, inst->_node, scale_idx + 1);
                        }
                    }
                }
                const auto& users = inst->get_node().get_users();
                if (users.size() == 1 && users.front()->get_output_layout(0).data_padding.is_dynamic()) {
                    inst = inst->get_user_insts().front();
                } else {
                    inst = nullptr;
                }
            }
        }
        return;
    }

    if (get_node().is_type<gather>() && _impl_params->output_layouts[0].data_padding.is_dynamic()) {
        if (can_be_optimized()) {
            _impl_params->output_layouts[0] = _impl_params->input_layouts[0];
        } else {
            reset_pad(*_impl_params, _node);
        }
        _active_output_layouts_slot = -1;
        return;
    }
    // Reset paddings used in the previous iteration for crop before executing do_runtime_in_place_crop
    if (get_config().get_disable_runtime_buffer_fusing() || find_in_place_crop_cache_slot() < 0) {
        for (auto* u : get_user_insts()) {
            if (u->get_node().is_type<crop>() && u->_impl_params->output_layouts[0].data_padding.is_dynamic()) {
                if (u->get_node().can_be_optimized() && !can_skip_runtime_in_place_crop_update(*u)) {
                    reset_pad(*u->_impl_params, u->_node);
                    u->_active_output_layouts_slot = -1;
                }
            }
        }
    }
}

void primitive_inst::do_runtime_skip_reorder() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("do_runtime_skip_reorder: " + id()));
    GPU_DEBUG_IF(get_config().get_disable_runtime_skip_reorder()) {
        return;
    }
    if (can_be_optimized()) {
        return;
    }

    if (!_impl_params->fused_desc.empty()) {
        return;
    }

    // set successive reorder can_be_optimized if layouts are same
    for (auto* u : get_user_insts()) {
        if (u->get_node().is_type<reorder>()) {
            if (u->get_node().can_be_optimized() && u->get_node().is_runtime_skippable()) {
                auto out_port_idx = u->get_node().get_dependency_with_port(0).second;
                if (out_port_idx == 0 && get_node().is_type<stateless_kv>()) {
                    GPU_DEBUG_TRACE_DETAIL << "[do runtime skip reorder] user " << u->id() << " ignored since it's stateless_kv's target output" << std::endl;
                    continue;
                }
                // If current node's output_node is not dynamic, the memory is already allocated at build time
                auto alloc_type = allocation_type::unknown;
                if (!get_node().is_dynamic_output_layout(out_port_idx) && static_cast<int64_t>(_outputs.size()) > out_port_idx) {
                    alloc_type = _outputs[out_port_idx]->get_allocation_type();
                }
                if (alloc_type == allocation_type::usm_device && u->is_output()) {
                    u->set_can_be_optimized(false);
                    GPU_DEBUG_TRACE_DETAIL << "[do runtime skip reorder] user " << u->id() << " cannot be optimized for that " << u->id()
                                           << " is reorder and output node" << std::endl;
                    continue;
                }
                GPU_DEBUG_TRACE_DETAIL << "[do runtime skip reorder] update shape for user " << u->id() << std::endl;
                u->update_shape();
                u->_update_shape_done_by_other = true;

                if (u->_impl_params->get_input_layout() == u->_impl_params->get_output_layout()) {
                    std::function<void(std::vector<primitive_inst*>)> update_memory_dependencies;
                    update_memory_dependencies = [&](std::vector<primitive_inst*> users) {
                        for (auto& user : users) {
                            GPU_DEBUG_TRACE_DETAIL << "[do runtime skip reorder] add " << id() << " to restriction list of " << user->id() << std::endl;
                            user->_runtime_memory_dependencies.insert(static_cast<uint32_t>(get_node().get_unique_id()));
                            if (user->can_be_optimized()) {
                                update_memory_dependencies(user->get_user_insts());
                            }
                        }
                    };

                    update_memory_dependencies(u->get_user_insts());
                    u->set_can_be_optimized(true);
                    GPU_DEBUG_TRACE_DETAIL << "[do runtime skip reorder] set user " << u->id() << " as can_be_optimized" << std::endl;
                } else {
                    u->set_can_be_optimized(false);
                    GPU_DEBUG_TRACE_DETAIL << "[do runtime skip reorder] user " << u->id()
                                           << " cannot be optimized for the mismatch between input layout and output layout" << std::endl;
                    GPU_DEBUG_TRACE_DETAIL << "[do runtime skip reorder]  * input_layout  : " << u->_impl_params->get_input_layout().to_short_string()
                                           << std::endl;
                    GPU_DEBUG_TRACE_DETAIL << "[do runtime skip reorder]  * output_layout : " << u->_impl_params->get_output_layout().to_short_string()
                                           << std::endl;
                }
            }
        }
    }
}

void primitive_inst::do_runtime_in_place_kv_cache() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("do_runtime_in_place_kv_cache: " + id()));
    if (!get_node().is_type<kv_cache>()) {
        return;
    }

    auto& kv_inst = downcast<kv_cache_inst>(*this);
    _impl_params->_can_be_optimized = false;

    if (_impl_params->get_input_layout(0).count() == 0) {
        return;
    }
    const auto& desc = get_node().as<kv_cache>().get_primitive();
    auto& past_layout = _impl_params->input_layouts[0];
    auto& new_layout = _impl_params->input_layouts[1];
    auto& present_layout = _impl_params->output_layouts[0];
    const auto& gather_axis = desc->gather_axis;
    const auto prev_batch_size = static_cast<size_t>(past_layout.get_shape()[gather_axis]);
    const auto beam_size = static_cast<size_t>(present_layout.get_shape()[gather_axis]);
    if (prev_batch_size != beam_size) {
        // If the previous batch size is not same as beam size, need explicit concat
        _impl_params->_can_be_optimized = false;
        return;
    }

    auto sequence_axis = kv_cache_inst::get_sequence_axis(desc->concat_axis, past_layout.get_partial_shape().size());
    if (static_cast<int>(present_layout.data_padding._dynamic_dims_mask[sequence_axis]) != 1) {
        return;
    }

    GPU_DEBUG_TRACE_DETAIL << "[do runtime kv_cache opt] " << id() << " initial present_layout : " << present_layout.to_string() << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "[do runtime kv_cache opt] " << id() << " initial past_layout : " << past_layout.to_string() << std::endl;
    if (desc->trim && kv_inst.get_trim_length() > 0) {
        GPU_DEBUG_TRACE_DETAIL << "[do runtime kv_cache opt] " << id() << " kv cache trim_length : " << kv_inst.get_trim_length() << std::endl;
        auto trimmed_past_shape = past_layout.get_shape();
        trimmed_past_shape[sequence_axis] -= kv_inst.get_trim_length();
        past_layout.set_partial_shape(trimmed_past_shape);
        auto past_layout_pad = past_layout.data_padding._upper_size[sequence_axis] + kv_inst.get_trim_length();
        kv_cache_inst::update_pad(past_layout, past_layout_pad, sequence_axis);
    }
    auto max_pad = kv_cache_inst::get_max_pad(past_layout, _deps[0].first->_max_output_layout_count[0], sequence_axis, "past_layout");
    const auto new_seq_len = static_cast<int64_t>(new_layout.get_shape()[sequence_axis]);
    // In chatbot scenario, when chat history must be stored in kvcache, new_seq_len may not be 1 even if max_pad is greater than 0
    if (max_pad - new_seq_len >= 0) {
        kv_cache_inst::update_pad(present_layout, max_pad - new_seq_len, sequence_axis);
        GPU_DEBUG_TRACE_DETAIL << "[do runtime_in_place_kv_cache] " << id() << " Updated present_layout's pad : " << present_layout.to_string() << std::endl;
        auto& variable = get_network().get_variable(desc->variable_info.variable_id);
        variable.set_layout(present_layout);

        if (desc->compressed) {
            auto* compressed_cache_variable = dynamic_cast<ov::intel_gpu::VariableStateIndirectKVCacheCompressed*>(&variable);
            OPENVINO_ASSERT(compressed_cache_variable != nullptr, "[GPU] compressed_cache_variable is null");
            auto& present_scales_layout = _impl_params->output_layouts[2];
            const auto sequence_axis = kv_cache_inst::get_scale_zp_sequence_axis();
            kv_cache_inst::update_pad(present_scales_layout, max_pad - new_seq_len, sequence_axis);
            GPU_DEBUG_TRACE_DETAIL << "[do runtime_in_place_kv_cache] " << id() << " Updated present_scale_layout's pad : " << present_scales_layout.to_string()
                                   << std::endl;

            compressed_cache_variable->get_compression_scale_state()->set_layout(present_scales_layout);
            if (desc->get_compression_zp_inputs_num() > 0) {
                auto& present_zp_layout = _impl_params->output_layouts[3];
                kv_cache_inst::update_pad(present_zp_layout, max_pad - new_seq_len, sequence_axis);
                GPU_DEBUG_TRACE_DETAIL << "[do runtime_in_place_kv_cache] " << id()
                                       << " Updated present_zp_layout's pad : " << present_scales_layout.to_string() << std::endl;

                compressed_cache_variable->get_compression_zp_state()->set_layout(present_zp_layout);
            }
        }

        GPU_DEBUG_TRACE_DETAIL << "[do_runtime_in_place_kv_cache] " << id() << "Updated variable with present_layout" << variable.get_layout().to_string()
                               << " is_set  = " << variable.is_set() << std::endl;
        if (past_layout.data_padding._upper_size[sequence_axis] > 0 && variable.is_set()) {
            kv_cache_inst::update_pad(past_layout, max_pad, sequence_axis);
            _impl_params->_can_be_optimized = true;

            if (desc->compressed) {
                auto& past_scale_layout = _impl_params->input_layouts[3];
                const auto sequence_axis = kv_cache_inst::get_scale_zp_sequence_axis();
                kv_cache_inst::update_pad(past_scale_layout, max_pad, sequence_axis);

                if (desc->get_compression_zp_inputs_num() > 0) {
                    auto& past_zp_layout = _impl_params->input_layouts[4];
                    kv_cache_inst::update_pad(past_zp_layout, max_pad, sequence_axis);
                }
            }
            GPU_DEBUG_TRACE_DETAIL << "[do_runtime_in_place_kv_cache] " << id() << " Updated past layout's pad : " << past_layout.to_string() << std::endl;
        }
    }
    GPU_DEBUG_TRACE_DETAIL << "[do runtime kv_cache opt] " << id() << " can be optimized: " << _impl_params->_can_be_optimized << std::endl;
}

void primitive_inst::do_runtime_skip_gather() {
    // Check pattern
    if (!get_node().is_type<gather>() || !get_node().is_runtime_skippable() || _impl_params->has_fused_primitives() ||
        _impl_params->get_input_layout(0).data_type != _impl_params->get_output_layout().data_type || get_node().get_dependency(1).is_constant() ||
        get_node().get_dependency(1).is_type<data>()) {
        return;
    }

    GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_gather] " << id() << " : check optimizability" << std::endl;

    auto input_shape = _impl_params->get_input_layout(0).get_shape();
    auto axis = _impl_params->typed_desc<gather>()->axis;
    auto idx_id = get_node().get_dependency(1).id();
    auto idx_shape = _impl_params->get_input_layout(1).get_shape();
    auto idx_rank = idx_shape.size();

    if (_impl_params->get_input_layout(0).count() == 0) {
        GPU_DEBUG_TRACE_DETAIL << "-- Cannot optimize because input is empty " << _impl_params->get_input_layout(0).to_short_string() << std::endl;
        set_can_be_optimized(false);
        return;
    }

    if (idx_rank != 1) {
        GPU_DEBUG_TRACE_DETAIL << "-- Cannot optimize because of its indices rank " << idx_rank << std::endl;
        set_can_be_optimized(false);
        return;
    }

    // Check runtime shape (need to reset can_be_optimized)
    if (idx_shape[0] != input_shape[axis]) {
        set_can_be_optimized(false);
        GPU_DEBUG_TRACE_DETAIL << "--- Cannot optimize because input shape[0] " << idx_shape[0] << " != input_shape[axis]" << input_shape[axis] << std::endl;
        return;
    }

    // If the overhead for checking the index is bigger than doing gather itself, it does not make sense for skipping
    const int MAX_INDICES_SIZE = 10 * 1024;
    if (input_shape[axis] > MAX_INDICES_SIZE) {
        GPU_DEBUG_TRACE_DETAIL << "--- Cannot optimize because data length along with the axis is too big" << input_shape[axis] << std::endl;
        set_can_be_optimized(false);
        return;
    }
    if (input_shape[axis] != 1) {
        auto queue_type = get_network().get_stream().get_queue_type();
        if (queue_type == QueueTypes::out_of_order) {
            get_network().get_stream().wait_for_events({_deps[1].first->get_impl_params()->out_event});
        } else {
            get_network().get_stream().finish();
        }
        mem_lock<int32_t, mem_lock_type::read> idx_data(dep_memory_ptr(1), get_network().get_stream());
        for (int64_t i = 0; i < static_cast<int32_t>(idx_shape[0]); ++i) {
            if (idx_data[i] != i) {
                GPU_DEBUG_TRACE_DETAIL << "--- Cannot optimize because idx_data [" << i << "] (" << idx_data[i] << ") != " << i << std::endl;
                if (_impl_params->output_layouts[0].data_padding.is_dynamic()) {
                    _impl_params->output_layouts[0].data_padding = padding();
                    _active_output_layouts_slot = -1;
                }
                // for runtime skippable nodes, if previous iter is skipped while this iter not, its output memory needs to be revalidate
                // as memory opt/release may be applied for these nodes to reduce memory footprint in previous iters
                if (can_be_optimized()) {
                    set_flag(ExecutionFlags::SHAPE_CHANGED);
                }
                set_can_be_optimized(false);
                return;
            }
        }
    }
    // propagate input layout including correct paddings.
    _impl_params->output_layouts[0] = _impl_params->input_layouts[0];
    _active_output_layouts_slot = -1;
    GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_gather] " << id() << " : can_be_optimized" << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Input layout : " << _impl_params->get_input_layout(0).to_short_string() << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Indices layout : " << _impl_params->get_input_layout(1).to_short_string() << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Gather axis : " << axis << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Output layout : " << _impl_params->get_output_layout().to_short_string() << std::endl;
    set_can_be_optimized(true);
}

void primitive_inst::do_runtime_skip_permute() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("do_runtime_skip_permute: " + id()));
    // Check pattern
    if (!get_node().is_type<permute>() || is_output() || !get_node().is_runtime_skippable() || _impl_params->has_fused_primitives() ||
        _impl_params->get_input_layout(0).data_type != _impl_params->get_output_layout().data_type) {
        return;
    }

    GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_permute] " << id() << " : check optimizability" << std::endl;
    auto desc = get_node().as<permute>().get_primitive();
    auto input_shape = _impl_params->get_input_layout(0).get_shape();
    const auto& permute_order = desc->permute_order;
    // Can skip if the transposed dim keeps the original order
    bool can_skip = true;
    auto permute_dest = permute_order;
    for (size_t i = 0; i < permute_order.size(); ++i) {
        permute_dest[permute_order[i]] = static_cast<uint16_t>(i);
    }
    int16_t prev_dim = -1;
    for (size_t i = 0; i < permute_dest.size(); ++i) {
        if (input_shape[i] > 1) {
            if (permute_dest[i] < prev_dim) {
                can_skip = false;
                break;
            }
            prev_dim = permute_dest[i];
        }
    }

    GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_permute] " << id() << " : can_be_optimized ? " << can_skip << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Input layout : " << _impl_params->get_input_layout(0).to_short_string() << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Output layout : " << _impl_params->get_output_layout().to_short_string() << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - permute order : ";
    for (auto order : permute_order) {
        GPU_DEBUG_TRACE_DETAIL << order << ",";
    }
    GPU_DEBUG_TRACE_DETAIL << std::endl;
    set_can_be_optimized(can_skip);
}

void primitive_inst::do_runtime_skip_strided_slice() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("do_runtime_skip_strided_slice: " + id()));
    // Check pattern
    if (!get_node().is_type<strided_slice>() || !get_node().is_runtime_skippable()) {
        return;
    }

    GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_strided_slice] " << id() << " : check optimizability" << std::endl;
    auto input_layout = _impl_params->get_input_layout(0);
    auto output_layout = _impl_params->get_output_layout();

    // Check runtime shape (need to reset can_be_optimized)
    if (input_layout != output_layout) {
        set_can_be_optimized(false);
        GPU_DEBUG_TRACE_DETAIL << "--- Cannot optimize because input layout(" << input_layout.to_short_string() << ") != output layout("
                               << output_layout.to_short_string() << ")" << std::endl;
        return;
    }

    GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_strided_slice] " << id() << " : can_be_optimized" << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Input layout : " << _impl_params->get_input_layout(0).to_short_string() << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Output layout : " << _impl_params->get_output_layout().to_short_string() << std::endl;
    set_can_be_optimized(true);
}

void primitive_inst::do_runtime_skip_broadcast() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("do_runtime_skip_broadcast: " + id()));
    // Check pattern
    if (!get_node().is_type<broadcast>() || !get_node().is_runtime_skippable()) {
        return;
    }

    GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_broadcast] " << id() << " : check optimizability" << std::endl;
    auto input_layout = _impl_params->get_input_layout(0);
    auto output_layout = _impl_params->get_output_layout();

    // Check runtime shape (need to reset can_be_optimized)
    if (input_layout != output_layout) {
        set_can_be_optimized(false);
        GPU_DEBUG_TRACE_DETAIL << "--- Cannot optimize because input layout(" << input_layout.to_short_string() << ") != output layout("
                               << output_layout.to_short_string() << ")" << std::endl;
        return;
    }

    GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_broadcast] " << id() << " : can_be_optimized" << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Input layout : " << _impl_params->get_input_layout(0).to_short_string() << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Output layout : " << _impl_params->get_output_layout().to_short_string() << std::endl;
    set_can_be_optimized(true);
}

void primitive_inst::do_runtime_in_place_concat() const {
    auto has_subgraph_dependency = [](std::vector<std::pair<const cldnn::primitive_inst*, int>> dependencies) {
        return std::any_of(dependencies.begin(), dependencies.end(), [](auto dependency) {
            return dependency.first && dependency.first->get_node().is_in_shape_of_subgraph();
        });
    };
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("do_runtime_in_place_concat: " + id()));
    GPU_DEBUG_IF(get_config().get_disable_runtime_buffer_fusing()) {
        return;
    }
    if (_update_shape_done_by_other) {
        return;
    }
    if (get_users().size() != 1) {
        return;
    }

    auto* concat_inst = get_user_insts().front();

    if (!concat_inst->get_node().is_type<concatenation>() || !concat_inst->get_node().can_be_optimized() || !concat_inst->get_node().is_runtime_skippable()) {
        return;
    }

    if (has_subgraph_dependency(concat_inst->dependencies())) {
        concat_inst->set_can_be_optimized(false);
        return;
    }
    // Currently does not support cascaded concats
    std::vector<primitive_inst*> concat_preds;
    for (auto pred : concat_inst->_deps) {
        concat_preds.push_back(pred.first);
    }

    GPU_DEBUG_TRACE_DETAIL << "[In place concat] Preparing for runtime buffer fusing" << std::endl;
    // Do shape_infer for all concat's preds and concat
    for (auto* pred : concat_preds) {
        if (!pred->_update_shape_done_by_other) {
            GPU_DEBUG_TRACE_DETAIL << "[In place concat] update shape for " << pred->id() << std::endl;
            pred->update_shape();
            pred->_update_shape_done_by_other = true;
        }
    }
    GPU_DEBUG_TRACE_DETAIL << "[In place concat] update shape for " << concat_inst->id() << std::endl;
    concat_inst->update_shape();
    concat_inst->_update_shape_done_by_other = true;
    layout concat_layout = concat_inst->_impl_params->get_output_layout();

    std::vector<kernel_impl_params> pred_params;
    std::vector<layout> preds_layouts;
    for (const auto& pred : concat_inst->_deps) {
        pred_params.push_back(*pred.first->_impl_params);
        preds_layouts.push_back(pred.first->_impl_params->get_output_layout());
    }

    if (!concat_inst->get_flag(ExecutionFlags::SHAPE_CHANGED)) {
        return;
    }

    // Reset the allocation flag when the output shape has changed, to allow buffer reallocation
    // by predecessors or by the concat primitive itself if in-place optimization is not possible
    concat_inst->_allocation_done_by_other = false;

    if (!concat_in_place_optimization::match(concat_inst->get_node(), *concat_inst->_impl_params, pred_params, true)) {
        concat_inst->set_can_be_optimized(false);
        GPU_DEBUG_TRACE_DETAIL << "[In place concat] " << concat_inst->id() << " cannot be optimized " << std::endl;

        // If the in-place concat optimization is not possible on this iteration, but it is applied
        // previously, we need to reset the paddings of its deps' output layouts to the natural
        // values.

        bool padding_reverted = false;
        size_t dep_idx = 0;
        for (auto& dep : concat_inst->_deps) {
            if (dep.first->_impl_params->output_layouts[0].data_padding != dep.first->get_node().get_output_layout(0).data_padding) {
                dep.first->set_flag(ExecutionFlags::SHAPE_CHANGED);
                dep.first->_impl_params->output_layouts[0].data_padding = dep.first->get_node().get_output_layout(0).data_padding;
                dep.first->_active_output_layouts_slot = -1;
                GPU_DEBUG_TRACE_DETAIL << "[In place concat] Revert padding of dep " << dep.first->id() << " : "
                                       << dep.first->_impl_params->output_layouts[0].to_string() << std::endl;
                padding_reverted = true;
            }
            if (dep_idx < concat_inst->_impl_params->input_layouts.size() &&
                concat_inst->_impl_params->input_layouts[dep_idx].data_padding != dep.first->get_node().get_output_layout(0).data_padding) {
                concat_inst->_impl_params->input_layouts[dep_idx].data_padding = dep.first->get_node().get_output_layout(0).data_padding;
                GPU_DEBUG_TRACE_DETAIL << "[In place concat] Revert padding of input " << dep_idx << " : "
                                       << concat_inst->_impl_params->input_layouts[dep_idx].to_string() << std::endl;
                padding_reverted = true;
            }
            ++dep_idx;
        }
        if (padding_reverted) {
            concat_inst->set_flag(ExecutionFlags::SHAPE_CHANGED);
        }

        return;
    }

    auto concat_axis = concat_inst->_impl_params->typed_desc<concatenation>()->axis;
    concat_in_place_optimization::update_in_place_concat_paddings(concat_layout, preds_layouts, concat_axis, true);
    size_t i = 0;
    for (auto& dep : concat_inst->_deps) {
        if (dep.first->_impl_params->output_layouts[0] != preds_layouts[i]) {
            dep.first->set_flag(ExecutionFlags::SHAPE_CHANGED);
            dep.first->_impl_params->output_layouts[0] = preds_layouts[i];
            dep.first->_active_output_layouts_slot = -1;
            GPU_DEBUG_TRACE_DETAIL << "[In place concat] Update padding of pred " << i << " : " << dep.first->_impl_params->output_layouts[0].to_string()
                                   << std::endl;
        }
        if (i < concat_inst->_impl_params->input_layouts.size() && concat_inst->_impl_params->input_layouts[i].data_padding != preds_layouts[i].data_padding) {
            concat_inst->_impl_params->input_layouts[i].data_padding = preds_layouts[i].data_padding;
            GPU_DEBUG_TRACE_DETAIL << "[In place concat] Update padding of input " << i << " : " << concat_inst->_impl_params->input_layouts[i].to_string()
                                   << std::endl;
        }
        ++i;
    }
    concat_inst->_impl_params->output_layouts[0] =
        concat_layout;  // TODO : Once this primitive_inst::can_be_optimized, consolidate it to impl_params->optimized
    concat_inst->_active_output_layouts_slot = -1;

    concat_inst->set_can_be_optimized(true);
    GPU_DEBUG_TRACE_DETAIL << "[In place concat] " << concat_inst->id() << ": can_be_optimized " << std::endl;
}

void primitive_inst::do_runtime_skip_scatter_update() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("do_runtime_skip_scatter_update: " + id()));
    // Check pattern
    if ((!get_node().is_type<scatter_update>() && !get_node().is_type<scatter_elements_update>() && !get_node().is_type<scatter_nd_update>()) ||
        !get_node().is_runtime_skippable()) {
        return;
    }

    GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_scatter_update] " << id() << " : check optimizability" << std::endl;
    const auto& input_layout = _impl_params->get_input_layout(0);
    const auto& output_layout = _impl_params->get_output_layout(0);
    const auto& idx_layout = _impl_params->get_input_layout(1);
    const auto& update_layout = _impl_params->get_input_layout(2);

    if ((idx_layout.count() > 0 && update_layout.count() > 0) || (get_node().is_type<scatter_elements_update>() && input_layout != output_layout)) {
        // set shape_change to realloc memory for same input shapes
        if (can_be_optimized()) {
            set_flag(ExecutionFlags::SHAPE_CHANGED);
        }
        set_can_be_optimized(false);
        GPU_DEBUG_TRACE_DETAIL << "--- Cannot optimize because idx_layout (" << idx_layout.to_short_string() << ") and update_layout("
                               << update_layout.to_short_string()
                               << ") are not zero"
                                  "or input layout is different than output layout"
                               << std::endl;
        return;
    }

    GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_scatter_update] " << id() << " : can_be_optimized" << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Input layout  : " << _impl_params->get_input_layout(0).to_short_string() << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Idx layout    : " << _impl_params->get_input_layout(1).to_short_string() << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Update layout : " << _impl_params->get_input_layout(2).to_short_string() << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "            - Output layout : " << _impl_params->get_output_layout().to_short_string() << std::endl;
    // set shape_change to realloc memory for same input shapes
    if (!can_be_optimized()) {
        set_flag(ExecutionFlags::SHAPE_CHANGED);
    }
    set_can_be_optimized(true);
}

void primitive_inst::do_runtime_in_place_crop() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("do_runtime_in_place_crop: " + id()));
    GPU_DEBUG_IF(get_config().get_disable_runtime_buffer_fusing()) {
        return;
    }

    if (_can_use_in_place_crop_cache) {
        const int32_t hit_slot = find_in_place_crop_cache_slot();
        if (hit_slot >= 0) {
            auto& entry = _in_place_crop_lru[static_cast<size_t>(hit_slot)];
            entry.lru_tick = ++_in_place_crop_lru_clock;
            for (size_t k = 0; k < _in_place_crop_users.size(); ++k) {
                auto* u = _in_place_crop_users[k].crop;
                auto* r = _in_place_crop_users[k].reshape;
                const auto& st = entry.user_states[k];

                const bool u_in_changed = !fast_layout_equal(u->_impl_params->input_layouts[0], st.crop_in0);
                const bool u_out_changed = !fast_layout_equal(u->_impl_params->output_layouts[0], st.crop_out0);
                const bool u_opt_changed = (u->can_be_optimized() != st.crop_can_be_optimized);
                if (u_in_changed) {
                    u->_impl_params->input_layouts[0] = st.crop_in0;
                }
                if (u_out_changed) {
                    u->_impl_params->output_layouts[0] = st.crop_out0;
                    u->_active_output_layouts_slot = -1;
                }
                if (st.has_crop_offset) {
                    if (u->_impl_params->input_offsets.empty()) {
                        u->_impl_params->input_offsets.push_back(st.crop_offset);
                    } else {
                        u->_impl_params->input_offsets[0] = st.crop_offset;
                    }
                }
                u->set_can_be_optimized(st.crop_can_be_optimized);
                u->_update_shape_done_by_other = true;
                u->set_flag(ExecutionFlags::SHAPE_CHANGED, u_in_changed || u_out_changed || u_opt_changed);

                if (r != nullptr) {
                    const bool r_in_changed = !fast_layout_equal(r->_impl_params->input_layouts[0], st.reshape_in0);
                    const bool r_out_changed = !fast_layout_equal(r->_impl_params->output_layouts[0], st.reshape_out0);
                    if (r_in_changed) {
                        r->_impl_params->input_layouts[0] = st.reshape_in0;
                    }
                    if (r_out_changed) {
                        r->_impl_params->output_layouts[0] = st.reshape_out0;
                        r->_active_output_layouts_slot = -1;
                    }
                    r->_update_shape_done_by_other = true;
                    r->set_flag(ExecutionFlags::SHAPE_CHANGED, r_in_changed || r_out_changed || u_opt_changed);
                }
            }
            return;
        }
    }

    for (auto* u : get_user_insts()) {
        if (u->get_node().is_type<crop>()) {
            if (u->get_node().can_be_optimized()) {
                const auto& crop_users = u->get_user_insts();
                primitive_inst* reshape_inst = (crop_users.size() == 1 && crop_users.front()->get_node().is_type<reshape>())
                                                   ? crop_users.front()
                                                   : nullptr;
                if (can_skip_runtime_in_place_crop_update(*u)) {
                    u->_update_shape_done_by_other = true;
                    u->unset_flag(ExecutionFlags::SHAPE_CHANGED);
                    if (u->can_be_optimized() && reshape_inst != nullptr) {
                        reshape_inst->_update_shape_done_by_other = true;
                        reshape_inst->unset_flag(ExecutionFlags::SHAPE_CHANGED);
                    }
                    continue;
                }

                if (u->_impl_params->output_layouts[0].data_padding.is_dynamic()) {
                    u->_impl_params->output_layouts[0].data_padding = u->_node->get_output_layout(0).data_padding;
                }

                GPU_DEBUG_TRACE_DETAIL << "[In place crop] update shape for " << u->id() << std::endl;
                u->update_shape();
                u->_update_shape_done_by_other = true;

                std::pair<const program_node*, layout> user_info;
                layout prev_reshape_layout;
                if (reshape_inst != nullptr) {
                    prev_reshape_layout = reshape_inst->_impl_params->get_output_layout();
                    if (!reshape_inst->_update_shape_done_by_other) {
                        GPU_DEBUG_TRACE_DETAIL << "[In place crop] update shape for " << reshape_inst->id() << std::endl;
                        reshape_inst->update_shape();
                        reshape_inst->_update_shape_done_by_other = true;
                    }
                    user_info.first = &reshape_inst->get_node();
                    user_info.second = reshape_inst->_impl_params->get_output_layout();
                }

                if (u->_deps.empty() || u->_deps[0].first != this) {
                    continue;
                }
                layout crop_layout = u->_impl_params->get_output_layout();
                auto pred_layout = _impl_params->get_output_layout(static_cast<size_t>(u->_deps[0].second));
                if (!crop_in_place_optimization::match(u->get_node(), *u->_impl_params, pred_layout, true)) {
                    u->set_can_be_optimized(false);
                    GPU_DEBUG_TRACE_DETAIL << "[In place crop] " << u->id() << " cannot be optimized " << std::endl;
                    continue;
                }

                auto crop_axis = u->_impl_params->typed_desc<crop>()->axis;
                auto offsets = u->_impl_params->input_offsets[0];
                if (crop_in_place_optimization::can_crop_be_optimized_along_feature(crop_layout, pred_layout)) {
                    // If there is a reshape user, we can still optimize when the reshape is able to
                    // propagate runtime padding (is_runtime_propagatable_padding() == true).
                    //
                    // This covers the TransposeSplitMatcher case: Transpose+Split(axis=0) over a
                    // packed QKV tensor [-1,3,H,S] is replaced by Split(axis=1), so each crop has
                    // shape [-1,1,H,S] with crop axis=1 (feature axis).  The following reshape
                    // squeezes that size-1 dim to [-1,H,S].
                    //
                    // For out0/out1 (→ Reshape → RoPE): is_runtime_propagatable_padding() is true
                    // because the downstream RoPE can handle the propagated padding via the standard
                    // dynamic-layout mechanism.
                    //
                    // For out2 (→ Reshape → vl_sdpa): is_runtime_propagatable_padding() is also true
                    // for the axis=1/size-1 pattern (see reshape_inst.h).  The CM kernel reads the
                    // dynamic padding offset via dedicated token_offset_q/token_offset_k/token_offset_v scalars
                    // (see vl_sdpa_opt.cpp), so it does NOT need shape_info — the offset is applied
                    // directly to the SVM pointer before dispatch.
                    //
                    // In both cases we update the reshape output layout so downstream nodes see the
                    // correct padded view — same as the simple_data_format path does below.
                    if (user_info.first) {
                        const auto* reshape_inst_node = static_cast<const reshape_node*>(user_info.first);
                        if (!reshape_inst_node->is_runtime_propagatable_padding()) {
                            u->set_can_be_optimized(false);
                            GPU_DEBUG_TRACE_DETAIL << "[In place crop] " << u->id() << " cannot be optimized " << std::endl;
                            continue;
                        }
                    }
                    if (!crop_in_place_optimization::update_in_place_crop_padding_along_feature(u->get_node(),
                                                                                                crop_layout,
                                                                                                pred_layout,
                                                                                                user_info,
                                                                                                offsets,
                                                                                                crop_axis,
                                                                                                true)) {
                        u->set_can_be_optimized(false);
                        GPU_DEBUG_TRACE_DETAIL << "[In place crop] " << u->id() << " cannot be optimized due to padding indivisibility" << std::endl;
                        continue;
                    }
                    // Install the padded crop layout and propagate the reshape
                    // output padding computed by the helper. Assigning the
                    // reshape output layout directly (mirroring the
                    // simple_data_format branch below) avoids a second
                    // reshape_inst->update_shape() call, which would run
                    // reshape_inst::calc_output_layouts and reset the padding
                    // to empty for reshape_mode::base.
                    u->_impl_params->output_layouts[0] = crop_layout;
                    if (user_info.first) {
                        reshape_inst->_impl_params->output_layouts[0] = user_info.second;
                        if (user_info.second != prev_reshape_layout) {
                            reshape_inst->set_flag(ExecutionFlags::SHAPE_CHANGED);
                        }
                    }
                    GPU_DEBUG_TRACE_DETAIL << "[In place crop] " << u->id() << " update_in_place_crop_padding_along_feature " << offsets << ", " << crop_axis
                                           << std::endl;
                } else if (crop_in_place_optimization::can_crop_be_optimized_simple_data_format(crop_layout, pred_layout)) {
                    if (!crop_in_place_optimization::update_in_place_crop_padding_simple_data_format(crop_layout,
                                                                                                     pred_layout,
                                                                                                     user_info,
                                                                                                     offsets,
                                                                                                     crop_axis,
                                                                                                     true)) {
                        u->set_can_be_optimized(false);
                        GPU_DEBUG_TRACE_DETAIL << "[In place crop] " << u->id() << " cannot be optimized due to padding indivisibility" << std::endl;
                        continue;
                    }
                    if (user_info.first) {
                        reshape_inst->_impl_params->output_layouts[0] = user_info.second;
                        if (user_info.second != prev_reshape_layout) {
                            reshape_inst->set_flag(ExecutionFlags::SHAPE_CHANGED);
                        }
                    }
                    GPU_DEBUG_TRACE_DETAIL << "[In place crop] " << u->id() << " update_in_place_crop_padding_simple_data_format " << offsets << ", "
                                           << crop_axis << std::endl;
                } else {
                    u->set_can_be_optimized(false);
                    GPU_DEBUG_TRACE_DETAIL << "[In place crop] " << u->id() << " cannot be optimized " << std::endl;
                    continue;
                }
                u->_impl_params->output_layouts[0] = crop_layout;
                u->set_can_be_optimized(true);
                GPU_DEBUG_TRACE_DETAIL << "[In place crop] " << u->id() << ": can_be_optimized " << std::endl;
            }
        }
    }

    if (_can_use_in_place_crop_cache) {
        bool all_static = std::all_of(_impl_params->output_layouts.begin(), _impl_params->output_layouts.end(), [](const layout& l) {
            return l.is_static();
        });
        for (size_t k = 0; all_static && k < _in_place_crop_users.size(); ++k) {
            const auto* u = _in_place_crop_users[k].crop;
            const auto* r = _in_place_crop_users[k].reshape;
            if (!u->_impl_params->output_layouts[0].is_static() ||
                (r != nullptr && !r->_impl_params->output_layouts[0].is_static())) {
                all_static = false;
            }
        }
        if (all_static) {
            size_t target_slot = 0;
            uint64_t min_tick = UINT64_MAX;
            for (size_t s = 0; s < kInPlaceCropLruCapacity; ++s) {
                if (!_in_place_crop_lru[s].valid) {
                    target_slot = s;
                    break;
                }
                if (fast_layouts_equal(_in_place_crop_lru[s].pred_output_layouts, _impl_params->output_layouts)) {
                    target_slot = s;
                    break;
                }
                if (_in_place_crop_lru[s].lru_tick < min_tick) {
                    min_tick = _in_place_crop_lru[s].lru_tick;
                    target_slot = s;
                }
            }

            auto& entry = _in_place_crop_lru[target_slot];
            entry.valid = true;
            entry.pred_output_layouts = _impl_params->output_layouts;
            entry.user_states.resize(_in_place_crop_users.size());
            for (size_t k = 0; k < _in_place_crop_users.size(); ++k) {
                const auto* u = _in_place_crop_users[k].crop;
                const auto* r = _in_place_crop_users[k].reshape;
                auto& st = entry.user_states[k];
                st.crop_in0 = u->_impl_params->input_layouts[0];
                st.crop_out0 = u->_impl_params->output_layouts[0];
                st.has_crop_offset = !u->_impl_params->input_offsets.empty();
                if (st.has_crop_offset) {
                    st.crop_offset = u->_impl_params->input_offsets[0];
                }
                st.crop_can_be_optimized = u->can_be_optimized();
                if (r != nullptr) {
                    st.reshape_in0 = r->_impl_params->input_layouts[0];
                    st.reshape_out0 = r->_impl_params->output_layouts[0];
                }
            }
            entry.lru_tick = ++_in_place_crop_lru_clock;
        }
    }
}

void primitive_inst::do_runtime_skip_contiguous_crop() {
    if (!get_node().is_type<crop>() || !get_node().as<crop>().can_runtime_contiguous_subbuffer()) {
        return;
    }

    auto& c_inst = static_cast<crop_inst&>(*this);
    GPU_DEBUG_IF(get_config().get_disable_runtime_buffer_fusing()) {
        c_inst.deactivate_contiguous_subbuffer();
        return;
    }

    const bool prev_skipped =
        can_be_optimized() ||
        (_impl_params->output_layouts[0].is_static() && fast_static_count(_impl_params->output_layouts[0]) == 0);

    if (is_output() || _deps.empty() || _impl_params->has_fused_primitives() || _impl_params->input_offsets.empty()) {
        c_inst.deactivate_contiguous_subbuffer();
        return;
    }

    auto in_mem = dep_memory_ptr(0);
    if (!in_mem || !memory_capabilities::is_usm_type(in_mem->get_allocation_type()) ||
        in_mem->get_mem_tracker() == nullptr || in_mem->buffer_ptr() == nullptr) {
        c_inst.deactivate_contiguous_subbuffer();
        return;
    }

    const auto& in_lay = _impl_params->get_input_layout(0);
    const auto& out_lay = _impl_params->get_output_layout(0);
    if (!in_lay.is_static() || !out_lay.is_static() ||
        in_lay.format != format::bfyx || out_lay.format != format::bfyx ||
        in_lay.data_type != out_lay.data_type ||
        in_lay.data_padding || out_lay.data_padding) {
        c_inst.deactivate_contiguous_subbuffer();
        return;
    }

    const auto& in_ps = in_lay.get_partial_shape();
    const auto& out_ps = out_lay.get_partial_shape();
    const int64_t rank = static_cast<int64_t>(in_ps.size());
    if (rank < 2 || rank > 4 || static_cast<int64_t>(out_ps.size()) != rank) {
        c_inst.deactivate_contiguous_subbuffer();
        return;
    }

    const auto crop_desc = _impl_params->typed_desc<crop>();
    const int64_t crop_axis = crop_desc->axis < 0 ? crop_desc->axis + rank : crop_desc->axis;
    if (crop_axis < 0 || crop_axis >= rank) {
        c_inst.deactivate_contiguous_subbuffer();
        return;
    }

    for (int64_t d = 0; d < crop_axis; ++d) {
        if (in_ps[d].get_length() != 1 || out_ps[d].get_length() != 1) {
            c_inst.deactivate_contiguous_subbuffer();
            return;
        }
    }
    if (out_ps[crop_axis].get_length() <= 0 || out_ps[crop_axis].get_length() > in_ps[crop_axis].get_length()) {
        c_inst.deactivate_contiguous_subbuffer();
        return;
    }
    int64_t inner_stride = 1;
    for (int64_t d = crop_axis + 1; d < rank; ++d) {
        const int64_t in_d = in_ps[d].get_length();
        if (in_d <= 0 || out_ps[d].get_length() != in_d) {
            c_inst.deactivate_contiguous_subbuffer();
            return;
        }
        inner_stride *= in_d;
    }

    // Extract element offset along crop_axis from _impl_params->input_offsets[0]
    // (populated via ov::intel_gpu::tensor_from_dims(startOffset, 0) in crop_inst::calc_output_layouts):
    //   rank 2: [b, f]       -> batch[0]=d0, feature[0]=d1, spatial(0, 0)
    //   rank 3: [b, f, y]    -> batch[0]=d0, feature[0]=d1, spatial(0, d2)   (spatial[1] = d2)
    //   rank 4: [b, f, y, x] -> batch[0]=d0, feature[0]=d1, spatial(d3, d2)  (spatial[1] = d2, spatial[0] = d3)
    const auto& off_t = _impl_params->input_offsets[0];
    tensor::value_type axis_off = 0;
    bool other_offs_zero = true;
    if (crop_axis == 0) {
        axis_off = off_t.batch[0];
        other_offs_zero = (off_t.feature[0] == 0 && off_t.spatial[0] == 0 && off_t.spatial[1] == 0);
    } else if (crop_axis == 1) {
        axis_off = off_t.feature[0];
        other_offs_zero = (off_t.batch[0] == 0 && off_t.spatial[0] == 0 && off_t.spatial[1] == 0);
    } else if (crop_axis == 2) {
        axis_off = off_t.spatial[1];
        other_offs_zero = (off_t.batch[0] == 0 && off_t.feature[0] == 0 && off_t.spatial[0] == 0);
    } else {
        axis_off = off_t.spatial[0];
        other_offs_zero = (off_t.batch[0] == 0 && off_t.feature[0] == 0 && off_t.spatial[1] == 0);
    }
    if (!other_offs_zero || axis_off < 0 || axis_off + out_ps[crop_axis].get_length() > in_ps[crop_axis].get_length()) {
        c_inst.deactivate_contiguous_subbuffer();
        return;
    }

    // On pre-Xe2 discrete GPUs (gfx_ver.major < 20), FC fake alignment does not roll back input0 buffer size;
    // avoid skipping when outer_rows > 1 is not 8-row aligned and an FC user reads port 0 directly.
    const size_t last_dim = static_cast<size_t>(out_ps[rank - 1].get_length());
    const size_t outer_rows = last_dim > 0 ? (out_lay.count() / last_dim) : 0;
    if (outer_rows > 1 && (outer_rows % 8) != 0) {
        const auto& dev_info = get_network().get_engine().get_device_info();
        if (dev_info.dev_type == device_type::discrete_gpu && dev_info.gfx_ver.major < 20) {
            for (const auto* u : get_user_insts()) {
                if (u->get_node().is_type<fully_connected>() && !u->_deps.empty() && u->_deps[0].first == this) {
                    c_inst.deactivate_contiguous_subbuffer();
                    return;
                }
            }
        }
    }

    const size_t elem_bytes = data_type_traits::size_of(out_lay.data_type);
    const size_t elem_offset = static_cast<size_t>(axis_off) * static_cast<size_t>(inner_stride);
    const size_t byte_offset = elem_offset * elem_bytes;
    const size_t out_bytes = out_lay.bytes_count();
    if (out_bytes == 0 || (byte_offset % 16) != 0 || (out_bytes % 16) != 0 ||
        byte_offset > in_mem->size() || out_bytes > in_mem->size() - byte_offset) {
        c_inst.deactivate_contiguous_subbuffer();
        return;
    }

    c_inst.bind_contiguous_subbuffer(in_mem, out_lay, byte_offset, prev_skipped);
    GPU_DEBUG_TRACE_DETAIL << "[Contiguous crop subbuffer] " << id() << " bound at byte_offset=" << byte_offset
                           << " size=" << out_bytes << std::endl;
}

void primitive_inst::do_runtime_skip_lora() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("do_runtime_skip_lora: " + id()));
    if (!get_node().is_type<lora>() || !get_node().is_runtime_skippable()) {
        return;
    }

    bool is_empty_lora = true;
    for (size_t i = 2; i < _impl_params->input_layouts.size(); ++i) {
        is_empty_lora &= _impl_params->get_input_layout(i).count() == 0;
    }

    if (is_empty_lora) {
        set_can_be_optimized(true);
        GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_lora] " << id() << " : can be optimized due to empty adapters" << std::endl;
    } else {
        set_can_be_optimized(false);
        GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_lora] " << id() << " cannot be optimized " << std::endl;
    }
}

void primitive_inst::do_runtime_skip_resample() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("do_runtime_skip_resample: " + id()));
    if (!get_node().is_type<resample>() || !get_node().is_runtime_skippable()) {
        return;
    }

    const auto& input_layout = _impl_params->get_input_layout(0);
    const auto& output_layout = _impl_params->get_output_layout();
    bool is_unchanged = input_layout == output_layout;
    if (is_unchanged) {
        set_can_be_optimized(true);
        GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_resample] " << id() << " can be optimized due to same input/output" << std::endl;
    } else {
        set_can_be_optimized(false);
        GPU_DEBUG_TRACE_DETAIL << "[do_runtime_skip_resample] " << id() << " cannot be optimized, input: " << input_layout.to_short_string()
                               << " , output: " << output_layout.to_short_string() << std::endl;
    }
}

bool primitive_inst::has_inner_networks() const {
    return (!_impl_params->inner_nets.empty());
}

void primitive_inst::add_dep_events(const std::vector<event::ptr>& events) {
    for (auto ev : events) {
        add_dep_event(std::move(ev));
    }
}

void primitive_inst::add_dep_event(event::ptr ev) {
    if (ev) {
        _impl_params->dep_events.push_back(ev);
    }
}

void primitive_inst::set_out_event(event::ptr&& ev) {
    _impl_params->out_event = ev;
}

void primitive_inst::reset_out_event() {
    if (_impl_params->out_event) {
        _impl_params->out_event->reset();
    }
}

void primitive_inst::clear_events() {
    _impl_params->dep_events.clear();
    _impl_params->out_event = nullptr;
}

void primitive_inst::set_flag(size_t flag, bool value) {
    _impl_params->flags.set(flag, value);
}
void primitive_inst::unset_flag(size_t flag) {
    _impl_params->flags.set(flag, false);
}

bool primitive_inst::get_flag(size_t flag) const {
    return _impl_params->flags.test(flag);
}

void primitive_inst::reset_flags() {
    _impl_params->flags.reset();
}

static bool has_dynamic_dependencies_insts(const cldnn::primitive_inst* prim_inst) {
    for (const auto& dep : prim_inst->dependencies()) {
        const cldnn::primitive_inst* dep_inst = dep.first;
        if (dep_inst->get_flag(ExecutionFlags::MEMORY_CHANGED)) {
            return true;
        }
        if (dep_inst->can_be_optimized() && has_dynamic_dependencies_insts(dep_inst)) {
            return true;
        }
    }
    return false;
}

static bool has_resettable_user_recursive(const program_node& node, std::unordered_set<const program_node*>& visited) {
    for (const auto* u : node.get_users()) {
        if (!visited.insert(u).second) {
            continue;
        }
        if (u->is_type<convolution>() || u->is_type<deconvolution>() || u->is_type<reduce>()) {
            return true;
        }
        if ((u->can_be_optimized() || u->is_runtime_skippable() || u->is_type<crop>() || u->is_type<concatenation>()) &&
            has_resettable_user_recursive(*u, visited)) {
            return true;
        }
    }
    return false;
}

void primitive_inst::prepare_primitive() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle(id() + "::prepare"));
    const auto& primitive_id = id();
    if (!_has_valid_input) {
        // For unfused network with dynamic_quantization, we may have empty/unused input
        GPU_DEBUG_TRACE_DETAIL << primitive_id << " does not have valid input. do nothing" << std::endl;
        return;
    }
    GPU_DEBUG_TRACE_DETAIL << "-------- Prepare primitive " << primitive_id << " (" << get_node().get_primitive()->type_string() << ") --------" << std::endl;

    const bool prev_execution_skipped =
        can_be_optimized() ||
        (_impl_params->output_layouts[0].is_static() && fast_static_count(_impl_params->output_layouts[0]) == 0);
    static constexpr size_t kInlineOrigOutputs = 4;
    const bool track_orig_outputs = !get_node().is_type<condition>() && !get_node().is_type<loop>();
    const size_t num_orig_outputs = _outputs.size();
    std::array<memory::ptr, kInlineOrigOutputs> orig_outputs_inline{};
    std::vector<memory::ptr> orig_outputs_overflow;
    if (track_orig_outputs) {
        if (num_orig_outputs <= kInlineOrigOutputs) {
            for (size_t i = 0; i < num_orig_outputs; ++i) {
                orig_outputs_inline[i] = _outputs[i];
            }
        } else {
            orig_outputs_overflow = _outputs;
        }
    }
    const bool output_reallocation_requested = _output_reallocation_requested ||
        (_remote_permute_output_alias && !get_network().is_output_remote_memory(*_remote_permute_output_alias));
    _output_reallocation_requested = false;
    _pending_shape_memo_slot = -1;

    const bool shape_memo_eligible = _can_memoize_shape_subgraph &&
                                     _impl != nullptr &&
                                     _impl->is_cpu() &&
                                     !can_be_optimized() &&
                                     !output_reallocation_requested &&
                                     _outputs.size() == 1 &&
                                     _outputs[0] != nullptr;
    if (shape_memo_eligible) {
        int32_t hit_memo_slot = -1;
        for (size_t s = 0; s < kShapeSubgraphMemoCapacity; ++s) {
            const auto& slot = _shape_subgraph_memo[s];
            if (!slot.valid || slot.saved_mem == nullptr || slot.num_root_layouts != _num_shape_roots) {
                continue;
            }
            bool roots_match = true;
            for (size_t r = 0; r < _num_shape_roots; ++r) {
                if (!fast_layout_equal(slot.root_layouts[r], _shape_roots[r]->get_shape_root_input_layout())) {
                    roots_match = false;
                    break;
                }
            }
            if (roots_match) {
                hit_memo_slot = static_cast<int32_t>(s);
                break;
            }
        }

        if (hit_memo_slot >= 0) {
            auto& slot = _shape_subgraph_memo[static_cast<size_t>(hit_memo_slot)];
            bool input_shape_changed = false;
            if (_deps.size() == _impl_params->input_layouts.size()) {
                for (size_t i = 0; i < _deps.size(); ++i) {
                    const auto& new_in = _deps[i].first->_impl_params->get_output_layout(_deps[i].second);
                    if (!fast_layout_equal(_impl_params->input_layouts[i], new_in)) {
                        _impl_params->input_layouts[i] = new_in;
                        input_shape_changed = true;
                    }
                }
            }
            bool root_shape_changed = input_shape_changed;
            if (get_node().is_in_shape_of_subgraph()) {
                for (size_t i = 0; i < _dependant_shape_of_insts.size(); ++i) {
                    if (_dependant_shape_of_insts[i]->get_flag(ExecutionFlags::SHAPE_CHANGED)) {
                        root_shape_changed = true;
                        break;
                    }
                }
            }
            const bool out_shape_changed = !fast_layouts_equal(_impl_params->output_layouts, slot.output_layouts);
            if (out_shape_changed) {
                _impl_params->output_layouts = slot.output_layouts;
                _active_output_layouts_slot = -1;
            }
            set_flag(ExecutionFlags::SHAPE_CHANGED,
                     root_shape_changed || out_shape_changed || (_active_shape_memo_slot != hit_memo_slot));

            auto& engine = get_network().get_engine();
            if (!_outputs[0] || !engine.is_the_same_buffer(*_outputs[0], *slot.saved_mem) ||
                !fast_layout_equal(_outputs[0]->get_layout(), slot.saved_mem->get_layout())) {
                _outputs[0] = slot.saved_mem;
                _max_output_layout_count[0] = slot.saved_mem->count();
                set_flag(ExecutionFlags::MEMORY_CHANGED);
                if (auto recorder = get_network().get_stream().get_recorder()) {
                    recorder->stop_recording();
                }
            }

            slot.lru_tick = ++_shape_memo_lru_clock;
            ++_shape_memo_hit_count;
            _active_shape_memo_slot = hit_memo_slot;
            set_flag(ExecutionFlags::SKIP);
            _update_shape_done_by_other = false;
            return;
        }

        if (_active_shape_memo_slot >= 0) {
            _outputs[0] = _shape_memo_scratch_output;
            _max_output_layout_count[0] = _shape_memo_scratch_max_count;
            _active_shape_memo_slot = -1;
            set_flag(ExecutionFlags::MEMORY_CHANGED);
            if (auto recorder = get_network().get_stream().get_recorder()) {
                recorder->stop_recording();
            }
        } else if (!_shape_memo_scratch_output) {
            _shape_memo_scratch_output = _outputs[0];
            _shape_memo_scratch_max_count = _max_output_layout_count[0];
        }
    }

    bool outputs_reallocated = false;
    const bool refresh_weights = is_dynamic() && _has_non_constant_weights;
    if ((is_dynamic() || get_node().is_in_shape_of_subgraph()) && !has_inner_networks()) {
        if (_has_skippable_concat_user) {
            do_runtime_in_place_concat();
        }
        update_shape();

        if (_impl_params->output_layouts[0].is_static() && fast_static_count(_impl_params->output_layouts[0]) == 0) {
            GPU_DEBUG_TRACE_DETAIL << id() << " : Skipping because output data is empty " << std::endl;
            set_flag(ExecutionFlags::SKIP);
        }

        // subgraph_input_changed can be available only shape_of is dynamic.
        // shape_of_subgraph for static shape_of could be run every inference if constant propagation does not work.
        if (get_node().is_in_shape_of_subgraph() && _dependant_shape_of_insts.front()->is_dynamic()) {
            bool subgraph_input_changed = false;
            for (size_t i = 0; i < _dependant_shape_of_insts.size(); i++) {
                if (_dependant_shape_of_insts[i]->get_flag(ExecutionFlags::SHAPE_CHANGED)) {
                    subgraph_input_changed = true;
                    break;
                }
            }
            if (!subgraph_input_changed) {
                GPU_DEBUG_TRACE_DETAIL << id() << " : Skipping execution because dependent shapeof node is not changed " << std::endl;
                set_flag(ExecutionFlags::SKIP);
            }
        }

        if (get_flag(ExecutionFlags::SKIP)) {
            _update_shape_done_by_other = false;  // reset
            return;
        }

        if (_node->is_type<read_value>()) {
            auto prim = get_node().as<read_value>().get_primitive();
            auto& variable = get_network().get_variable(prim->variable_id);

            if (variable.is_set() && can_be_optimized()) {
                set_flag(ExecutionFlags::SKIP);
            }
        }

        // Check successor reorder if layouts are same
        // Need to set can_be_optimized for user reorder at predecessor because
        // if the user is can_be_optimized and output node then current nodes' output should be allocated to host.
        if (_has_runtime_skip_or_pad_ops) {
            do_runtime_skip_reorder();
            do_runtime_skip_gather();
            update_paddings();
            do_runtime_in_place_kv_cache();
            do_runtime_skip_permute();
            do_runtime_skip_strided_slice();
            do_runtime_skip_broadcast();
            do_runtime_skip_scatter_update();
            do_runtime_skip_lora();
            do_runtime_in_place_crop();
            do_runtime_skip_contiguous_crop();
            do_runtime_skip_resample();
        }

        if (can_be_optimized() && get_node().is_type<permute>() && get_node().is_runtime_skippable() && output_memory_ptr() &&
            get_network().is_output_remote_memory(*output_memory_ptr()) &&
            (!input_memory_ptr() || !get_network().get_engine().is_the_same_buffer(input_memory(), output_memory()))) {
            set_can_be_optimized(false);
            if (prev_execution_skipped) {
                set_flag(ExecutionFlags::SHAPE_CHANGED);
            }
        }

        const bool slot_fusion_validated =
            (_active_output_layouts_slot >= 0 &&
             _output_layouts_lru[static_cast<size_t>(_active_output_layouts_slot)].valid &&
             _output_layouts_lru[static_cast<size_t>(_active_output_layouts_slot)].fusion_validated);
        const bool can_skip_fusion_check = !_needs_fusion_check ||
            (!_use_unfused_subgraph && _impl != nullptr &&
             (slot_fusion_validated ||
              (_fusion_validated_once && !get_flag(ExecutionFlags::SHAPE_CHANGED) &&
               std::none_of(_deps.begin(), _deps.end(), [](const auto& d) {
                   return d.first->get_flag(ExecutionFlags::SHAPE_CHANGED);
               }))));
        if (!can_skip_fusion_check) {
            if (!is_valid_fusion()) {
                OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("unfused_subgraph_build: " + id()));
                get_unfused_subgraph();
                _use_unfused_subgraph = true;
                _fusion_validated_once = false;
                if (_active_output_layouts_slot >= 0 && _output_layouts_lru[static_cast<size_t>(_active_output_layouts_slot)].valid) {
                    _output_layouts_lru[static_cast<size_t>(_active_output_layouts_slot)].fusion_validated = false;
                }
                const bool out_of_order_queue = get_network().get_stream().get_queue_type() == QueueTypes::out_of_order;
                if (out_of_order_queue) {
                    for (auto& input : _exec_deps) {
                        add_dep_event(input->get_impl_params()->out_event);
                    }
                }
                return;
            }
            _fusion_validated_once = true;
            if (_active_output_layouts_slot >= 0 && _output_layouts_lru[static_cast<size_t>(_active_output_layouts_slot)].valid && _impl != nullptr) {
                _output_layouts_lru[static_cast<size_t>(_active_output_layouts_slot)].fusion_validated = true;
            }
        }

        if (_use_unfused_subgraph) {
            // The output still points to the unfused subgraph's buffer, so re-select impl and reallocate output.
            _use_unfused_subgraph = false;
            clear_inst_impl_lru();
            clear_output_memory();
            set_flag(ExecutionFlags::SHAPE_CHANGED);
        }

        auto refresh_paged_attention_memory_deps = [&]() {
            std::vector<event::ptr> dependencies_events;
            bool has_runtime_deps = false;
            bool need_queue_finish = false;
            for (auto i : get_node().get_lockable_input_ids()) {
                if (i >= _deps.size() || get_node().is_fused_dep(i)) {
                    continue;
                }
                auto& dep = _deps[i].first;
                auto& dep_port = _deps[i].second;
                _impl_params->memory_deps[i] = dep->output_memory_ptr(dep_port);
                if (!dep->get_node().is_type<input_layout>() && !dep->get_node().is_type<data>() &&
                    !(dep->get_node().get_selected_impl() ? dep->get_node().get_selected_impl()->is_cpu()
                                                          : dep->get_node().get_preferred_impl_type() == impl_types::cpu)) {
                    has_runtime_deps = true;
                    if (dep->get_impl_params()->out_event) {
                        dependencies_events.push_back(dep->get_impl_params()->out_event);
                    } else {
                        need_queue_finish = true;
                    }
                }
            }
            if (has_runtime_deps) {
                if (!need_queue_finish) {
                    get_network().get_stream().wait_for_events(dependencies_events);
                } else {
                    get_network().get_stream().finish();
                }
            }
        };

        // Try update impl if current impl is dynamic because opt kernel may be added to impl cache through async compilation.
        // Update weights when impl changed (or dynamic non-constant weights), and reallocate outputs whenever shape or impl changed.
        const bool shape_changed = get_flag(ExecutionFlags::SHAPE_CHANGED);
        const bool can_use_async_compilation =
            (!_never_uses_async_compilation && (shape_changed || !_impl || _impl->is_dynamic()))
                ? use_async_compilation()
                : false;
        if (shape_changed || !_impl || (_impl->is_dynamic() && can_use_async_compilation)) {
            if (get_node().is_type<paged_attention>()) {
                refresh_paged_attention_memory_deps();
            }
            update_impl(can_use_async_compilation);
            if (_needs_fusion_check && !_use_unfused_subgraph && _fusion_validated_once && _impl != nullptr &&
                _active_output_layouts_slot >= 0 && _output_layouts_lru[static_cast<size_t>(_active_output_layouts_slot)].valid) {
                _output_layouts_lru[static_cast<size_t>(_active_output_layouts_slot)].fusion_validated = true;
            }
            if (get_flag(ExecutionFlags::IMPL_CHANGED)) {
                bool weights_fast_pathed = false;
                if (!refresh_weights && _active_inst_impl_slot >= 0 &&
                    _inst_impl_lru[static_cast<size_t>(_active_inst_impl_slot)].valid &&
                    _inst_impl_lru[static_cast<size_t>(_active_inst_impl_slot)].cached_weights_layout.has_value()) {
                    auto& slot_entry = _inst_impl_lru[static_cast<size_t>(_active_inst_impl_slot)];
                    const auto& expected_layout = *slot_entry.cached_weights_layout;
                    memory::ptr cached_weights_memory = nullptr;
                    if (const auto* sole = _reordered_weights_cache.sole_entry(); sole != nullptr) {
                        auto locked_mem = slot_entry.cached_weights_mem.lock();
                        if (locked_mem && sole->second == locked_mem) {
                            cached_weights_memory = std::move(locked_mem);
                        }
                    }
                    if (!cached_weights_memory) {
                        cached_weights_memory = _reordered_weights_cache.get(expected_layout);
                        if (cached_weights_memory) {
                            slot_entry.cached_weights_mem = cached_weights_memory;
                        }
                    }
                    if (cached_weights_memory &&
                        (expected_layout.format != cldnn::format::custom ||
                         expected_layout.format.traits() == cached_weights_memory->get_layout().format.traits()) &&
                        (!requires_imad_isv4_padding_initialization(expected_layout) ||
                         !get_network().get_engine().is_the_same_buffer(*cached_weights_memory,
                                                                        *dep_memory_ptr(get_node().get_primitive()->input.size())))) {
                        _impl_params->weights_layout = expected_layout;
                        weights_fast_pathed = true;
                    }
                }
                if (!weights_fast_pathed) {
                    update_weights();
                    if (!refresh_weights && _active_inst_impl_slot >= 0 &&
                        _inst_impl_lru[static_cast<size_t>(_active_inst_impl_slot)].valid &&
                        (get_node().is_type<fully_connected>() || get_node().is_type<convolution>() || get_node().is_type<deconvolution>())) {
                        auto& slot_entry = _inst_impl_lru[static_cast<size_t>(_active_inst_impl_slot)];
                        slot_entry.cached_weights_layout = _impl_params->weights_layout;
                        if (_impl_params->weights_layout.has_value()) {
                            slot_entry.cached_weights_mem = _reordered_weights_cache.get(*_impl_params->weights_layout);
                        } else {
                            slot_entry.cached_weights_mem.reset();
                        }
                    }
                }
            }
            if (shape_changed || get_flag(ExecutionFlags::IMPL_CHANGED)) {
                realloc_if_needed(prev_execution_skipped);
                outputs_reallocated = true;
            }
        }

        if (refresh_weights && !get_flag(ExecutionFlags::IMPL_CHANGED)) {
            // A cached layout does not guarantee that runtime weight contents are unchanged.
            update_weights();
        }

        // StatelessKV uses following result's memory, which may change due to SetOutput or other reason.
        // So call realloc to update memory even if the input shapes haven't been changed
        if (get_node().is_type<stateless_kv>() && !outputs_reallocated) {
            realloc_if_needed(prev_execution_skipped);
        }

        // Paged Attention may require dispatch data update and internal buffers reallocation
        // even if the input shapes haven't been changed
        if (get_node().is_type<paged_attention>() && !shape_changed && !get_flag(ExecutionFlags::IMPL_CHANGED)) {
            const auto pa_desc = _impl_params->typed_desc<paged_attention>();
            const auto& q_ps = _impl_params->get_input_layout(cldnn::paged_attention::PagedAttentionInputIdx::QUERY).get_partial_shape();
            const auto& past_ps = _impl_params->get_input_layout(cldnn::paged_attention::PagedAttentionInputIdx::PAST_LENS).get_partial_shape();
            if (!q_ps.is_static() || !past_ps.is_static() || q_ps[0].get_length() != past_ps[0].get_length() ||
                pa_desc->has_adaptive_rkv || pa_desc->has_xattention) {
                refresh_paged_attention_memory_deps();
            }
            if (_impl->requires_update(*this, *_impl_params)) {
                _impl->update(*this, *_impl_params);
                set_flag(ExecutionFlags::SHAPE_CHANGED);

                realloc_if_needed(prev_execution_skipped);
                outputs_reallocated = true;
            }
        }

        OPENVINO_ASSERT(_impl_params->get_output_layout().is_static(),
                        "[GPU] Can't execute ",
                        primitive_id,
                        " primitive as output layout is dynamic in runtime");
    }
    _update_shape_done_by_other = false;  // reset
    OPENVINO_ASSERT(_impl != nullptr, "[GPU] Implementation is nullptr for ", primitive_id, " primitive");

    // Re-acquire output memory after an external binding change or a double-buffer flip.
    if (is_dynamic() && !has_inner_networks() && !_outputs.empty() &&
        (!_outputs[0] || (!outputs_reallocated && output_reallocation_requested))) {
        realloc_if_needed(prev_execution_skipped);
        set_flag(ExecutionFlags::MEMORY_CHANGED);
    }

    bool need_args_update = get_flag(ExecutionFlags::IMPL_CHANGED) ||
                            get_flag(ExecutionFlags::MEMORY_CHANGED) ||
                            get_flag(ExecutionFlags::ARG_UPDATE_REQUIRED) ||
                            (get_flag(ExecutionFlags::SHAPE_CHANGED) && _impl->is_dynamic());

    // Output buffer may be changed under the following conditions, so we need to set args to kernel on each iteration
    if ((is_dynamic() && (need_args_update || refresh_weights)) || has_mutable_input() || is_output() || has_dynamic_dependencies_insts(this) ||
        _use_shared_kernels) {
        // For ocl_v2 impls we call set args based in flag in the execute() impl, so need to update the flag here
        set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
        set_arguments();
    }
    on_execute();

    if (shape_memo_eligible && _impl->is_cpu() && !can_be_optimized() && !get_flag(ExecutionFlags::SKIP) &&
        !_use_unfused_subgraph && _outputs.size() == 1 && _outputs[0] != nullptr) {
        _shape_memo_scratch_output = _outputs[0];
        _shape_memo_scratch_max_count = _max_output_layout_count[0];
        const auto& out_lay = _impl_params->output_layouts[0];
        if (out_lay.is_static()) {
            const size_t out_bytes = out_lay.bytes_count();
            if (out_bytes > 0 && out_bytes <= 256) {
                size_t target_slot = 0;
                uint64_t min_tick = UINT64_MAX;
                for (size_t s = 0; s < kShapeSubgraphMemoCapacity; ++s) {
                    if (!_shape_subgraph_memo[s].valid) {
                        target_slot = s;
                        break;
                    }
                    if (_shape_subgraph_memo[s].lru_tick < min_tick) {
                        min_tick = _shape_subgraph_memo[s].lru_tick;
                        target_slot = s;
                    }
                }
                auto& engine = get_network().get_engine();
                auto alloc_type = _outputs[0]->get_allocation_type();
                if (alloc_type == allocation_type::unknown) {
                    alloc_type = engine.supports_allocation(allocation_type::usm_host)
                                     ? allocation_type::usm_host
                                     : engine.get_lockable_preferred_memory_allocation_type();
                }
                auto& slot = _shape_subgraph_memo[target_slot];
                if (slot.saved_mem != nullptr && slot.saved_mem->get_allocation_type() == alloc_type &&
                    slot.saved_mem->get_mem_tracker() != nullptr &&
                    slot.saved_mem->get_mem_tracker()->size() >= out_bytes) {
                    if (!fast_layout_equal(slot.saved_mem->get_layout(), out_lay)) {
                        slot.saved_mem = engine.reinterpret_buffer(*slot.saved_mem, out_lay);
                    }
                } else {
                    slot.saved_mem = engine.allocate_memory(out_lay, alloc_type, false);
                }
                slot.num_root_layouts = _num_shape_roots;
                for (size_t r = 0; r < _num_shape_roots; ++r) {
                    slot.root_layouts[r] = _shape_roots[r]->get_shape_root_input_layout();
                }
                slot.output_layouts = _impl_params->output_layouts;
                slot.lru_tick = ++_shape_memo_lru_clock;
                slot.valid = false;
                _outputs[0] = slot.saved_mem;
                _max_output_layout_count[0] = slot.saved_mem->count();
                _active_shape_memo_slot = static_cast<int32_t>(target_slot);
                _pending_shape_memo_slot = static_cast<int32_t>(target_slot);
                set_flag(ExecutionFlags::MEMORY_CHANGED);
                if (auto recorder = get_network().get_stream().get_recorder()) {
                    recorder->stop_recording();
                }
            }
        }
    }

    if (track_orig_outputs) {
        if (num_orig_outputs != _outputs.size()) {
            set_flag(ExecutionFlags::MEMORY_CHANGED);
        } else {
            for (size_t i = 0; i < num_orig_outputs; ++i) {
                const auto& orig_out = (num_orig_outputs <= kInlineOrigOutputs) ? orig_outputs_inline[i] : orig_outputs_overflow[i];
                const auto& curr_out = _outputs[i];
                if (orig_out.get() == curr_out.get()) {
                    continue;
                }
                if ((!orig_out && curr_out) || (orig_out && !curr_out) ||
                    !get_network().get_engine().is_the_same_buffer(*orig_out, *curr_out)) {
                    set_flag(ExecutionFlags::MEMORY_CHANGED);
                    break;
                }
            }
        }
    }
    GPU_DEBUG_TRACE << id() << ": execute " << _impl->get_kernel_name() << " (is_dynamic=" << _impl->is_dynamic() << ", "
                    << "can_be_optimized=" << can_be_optimized() << ")" << std::endl;

    const bool out_of_order_queue = get_network().get_stream().get_queue_type() == QueueTypes::out_of_order;
    if (!_exec_deps.empty()) {
        // Prepare dependencies events in case of OOO queue, CPU implementation,
        // or optimized_out impl which has CPU users (needs_completion_event() && !is_output() condition)
        if (out_of_order_queue || (_impl->is_cpu() && !can_be_optimized()) || (can_be_optimized() && needs_completion_event() && !is_output())) {
            for (auto& input : _exec_deps) {
                add_dep_event(input->get_impl_params()->out_event);
            }
        }
    }

    // After all dependencies are configured, check if the current primitive instance requires its output memory to be reset (e.g., when its user
    // is a convolution that requires zeroed-out data paddings)
    if (is_dynamic() && need_reset_output_memory() && !can_be_optimized() && !get_node().is_type<input_layout>()) {
        const auto& users = get_user_insts();
        const auto skip_concat = users.size() == 1 && users.front()->get_node().is_type<concatenation>() && users.front()->get_node().is_runtime_skippable() &&
                                 users.front()->_allocation_done_by_other;
        const auto skip_reset = skip_concat;

        if (!skip_reset) {
            for (const auto& output : _outputs) {
                if (output != nullptr) {
                    GPU_DEBUG_TRACE_DETAIL << id() << " : Resetting output memory (" << output->buffer_ptr() << ")" << std::endl;
                    // Use marker to ensure proper synchronization for both events and barriers
                    auto dep_events = out_of_order_queue ? std::vector<event::ptr>{get_network().get_stream().enqueue_marker(_impl_params->dep_events)}
                                                         : std::vector<event::ptr>{};
                    // Add dependency event for the output fill operation but do not sync with host
                    add_dep_event(output->fill(get_network().get_stream(), dep_events, false));
                }
            }
        }
    }

    // Replace multiple events with single grouped event in case of barriers synchronization to prevent `_last_barrier_ev` usage as a dependency
    // event of optimized_out instance's users, which may lead to unwanted extra synchronization of CPU impls with GPU kernels
    if (get_node().is_in_shape_of_subgraph() && can_be_optimized() && _impl_params->dep_events.size() > 1 && out_of_order_queue) {
        auto grouped_ev = get_network().get_stream().group_events(_impl_params->dep_events);
        _impl_params->dep_events = {grouped_ev};
    }
}

void primitive_inst::execute() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle(id() + "::execute"));
    GPU_DEBUG_PROFILED_STAGE(instrumentation::pipeline_stage::inference);
    if (get_flag(ExecutionFlags::SKIP)) {
        set_out_event(get_network().get_stream().aggregate_events(_impl_params->dep_events));
        return;
    }

    if (_use_unfused_subgraph) {
        GPU_DEBUG_TRACE << "Now execute unfused subgraph  " << _node->id() << std::endl;
        for (auto& d : _deps) {
            if (!d.first->get_node().is_type<data>()) {
                auto allocated_mem = d.first->output_memory_ptr(d.second);
                auto actual_input_layout = d.first->get_output_layout(d.second);
                auto& engine = get_network().get_engine();
                cldnn::memory_ptr actual_mem = nullptr;
                // Need to use actual layout, not the fake aligned memory layout
                if (actual_input_layout.count() != 0) {
                    actual_mem = engine.reinterpret_buffer(*allocated_mem, actual_input_layout);
                } else {
                    actual_mem = engine.allocate_memory(actual_input_layout);
                }
                auto port_id = tag_port_number(d.first->id(), d.second);
                GPU_DEBUG_TRACE_DETAIL << "set_input_data " << port_id << "  " << actual_mem << std::endl;
                if (actual_mem) {
                    _unfused_subgraph->set_input_data(port_id, std::move(actual_mem));
                }
            }
        }
        GPU_DEBUG_TRACE_DETAIL << "[Start] Executing unfused subgraph of " << id() << std::endl;
        auto outputs = _unfused_subgraph->execute(_impl_params->dep_events);
        GPU_DEBUG_TRACE_DETAIL << "[End] Finished executing unfused subgraph of " << id() << std::endl;

        auto last_fd = _impl_params->fused_desc.back();
        auto last_prim_id = last_fd.desc->id;

        OPENVINO_ASSERT(outputs.find(last_prim_id) != outputs.end(), "[GPU] Can't find output primitive ", last_prim_id, " for unfused subgraph");

        auto subgraph_output = outputs.at(last_prim_id).get_memory();
        // Consumers rebind kernel arguments only when MEMORY_CHANGED is set.
        if (!_outputs[0] || !get_network().get_engine().is_the_same_buffer(*_outputs[0], *subgraph_output)) {
            set_flag(ExecutionFlags::MEMORY_CHANGED);
        }
        // The pooled fused output would otherwise stay registered to this primitive until network destruction.
        release_and_clear_output_memory();
        _outputs[0] = std::move(subgraph_output);

        _impl_params->output_layouts[0] = _unfused_subgraph->get_output_layout(last_prim_id);
        _active_output_layouts_slot = -1;
        set_out_event(outputs.at(last_prim_id).get_event());
        return;
    }

    set_out_event(_impl->execute(_impl_params->dep_events, *this));
    if (_pending_shape_memo_slot >= 0) {
        _shape_subgraph_memo[static_cast<size_t>(_pending_shape_memo_slot)].valid = true;
        _pending_shape_memo_slot = -1;
    }

    GPU_DEBUG_IF(!get_config().get_dump_profiling_data_path().empty() || !get_config().get_average_counters().empty()) {
        auto ev = _impl_params->out_event;
        get_network().get_stream().wait_for_events({ev});

        if (ev != nullptr) {
            auto profiling_info = ev->get_profiling_info();
            for (const auto& interval : profiling_info) {
                if (interval.stage == cldnn::instrumentation::profiling_stage::executing) {
                    GPU_DEBUG_CODE(stage_prof.set_custom_stage_duration(interval.value->value()));
                }
            }
        }
    }
}

void primitive_inst::set_arguments() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("set_arguments: " + id()));
    GPU_DEBUG_PROFILED_STAGE(instrumentation::pipeline_stage::set_arguments);
    OPENVINO_ASSERT(_has_valid_input, id(), " has invalid/unset input");
    _impl->set_arguments(*this);
}

void primitive_inst::build_deps() {
    if (_deps.empty() && !get_node().get_dependencies().empty()) {
        _deps = get_network().get_primitives(get_node().get_dependencies());
        _exec_deps = build_exec_deps(_deps);
        _dynamic_dep_indices.clear();
        _dynamic_dep_indices.reserve(_deps.size());
        for (size_t i = 0; i < _deps.size(); ++i) {
            if (!_deps[i].first->get_node().is_type<data>()) {
                _dynamic_dep_indices.push_back(i);
            }
        }
    }
}

void primitive_inst::configure_shape_of_dependencies() {
    if (_dependant_shape_of_insts.empty()) {
        for (const auto* shape_of : get_node().get_dependant_shape_of_nodes()) {
            _dependant_shape_of_insts.push_back(get_network().get_primitive(shape_of->id()).get());
        }
    }
}

void primitive_inst::classify_pure_shape_dataflow() {
    _value_purely_from_shapes = false;
    _num_shape_roots = 0;
    _shape_roots.fill(nullptr);

    if (!_node || has_inner_networks() || _has_non_constant_weights) {
        return;
    }
    const auto& node = get_node();
    if (node.get_primitive()->is_shape_of_subgraph_root || node.is_type<mutable_data>()) {
        return;
    }

    if (node.is_type<data>()) {
        _value_purely_from_shapes = true;
        return;
    }

    auto append_unique_root = [](std::array<const primitive_inst*, kMaxShapeRoots>& dst,
                                 uint8_t& count,
                                 const primitive_inst* root) -> bool {
        for (size_t i = 0; i < count; ++i) {
            if (dst[i] == root) {
                return true;
            }
        }
        if (count >= kMaxShapeRoots) {
            return false;
        }
        dst[count++] = root;
        return true;
    };

    if (node.is_type<shape_of>()) {
        if (_deps.empty()) {
            return;
        }
        std::array<const primitive_inst*, kMaxShapeRoots> roots{};
        uint8_t n_roots = 0;
        roots[n_roots++] = this;
        for (size_t k = 1; k < _deps.size(); ++k) {
            const auto* dep_inst = _deps[k].first;
            if (dep_inst == nullptr || !dep_inst->_value_purely_from_shapes) {
                return;
            }
            for (size_t r = 0; r < dep_inst->_num_shape_roots; ++r) {
                if (!append_unique_root(roots, n_roots, dep_inst->_shape_roots[r])) {
                    return;
                }
            }
        }
        _shape_roots = roots;
        _num_shape_roots = n_roots;
        _value_purely_from_shapes = true;
        return;
    }

    const bool is_deterministic_value_op =
        node.is_type<eltwise>() ||
        (node.is_type<gather>() && !node.as<gather>().get_primitive()->compressed_weights) ||
        node.is_type<strided_slice>() ||
        node.is_type<slice>() ||
        node.is_type<concatenation>() ||
        node.is_type<reshape>() ||
        node.is_type<permute>() ||
        node.is_type<broadcast>() ||
        (node.is_type<reorder>() && !node.as<reorder>().get_primitive()->weights_reorder_params) ||
        node.is_type<select>() ||
        node.is_type<reduce>() ||
        node.is_type<range>() ||
        node.is_type<tile>() ||
        node.is_type<crop>() ||
        node.is_type<activation>();
    if (!is_deterministic_value_op || _deps.empty()) {
        return;
    }

    for (const auto& fd : node.get_fused_primitives()) {
        if (!fd.is_type<reorder>() && !fd.is_type<eltwise>() && !fd.is_type<activation>() &&
            !fd.is_type<quantize>() && !fd.is_type<reshape>()) {
            return;
        }
    }

    std::array<const primitive_inst*, kMaxShapeRoots> roots{};
    uint8_t n_roots = 0;
    for (const auto& dep : _deps) {
        const auto* dep_inst = dep.first;
        if (dep_inst == nullptr || !dep_inst->_value_purely_from_shapes) {
            return;
        }
        for (size_t r = 0; r < dep_inst->_num_shape_roots; ++r) {
            if (!append_unique_root(roots, n_roots, dep_inst->_shape_roots[r])) {
                return;
            }
        }
    }

    _shape_roots = roots;
    _num_shape_roots = n_roots;
    _value_purely_from_shapes = true;
}

void primitive_inst::configure_runtime_caches() {
    _runtime_caches_configured = true;
    _can_use_realloc_outputs_cache = false;
    _can_use_in_place_crop_cache = false;
    _can_memoize_shape_subgraph = false;
    _fc_outer_deps_for_realloc_cache.clear();
    _fc_users_where_this_is_fused_dep.clear();
    _in_place_crop_users.clear();
    clear_in_place_crop_lru();

    if (!_node) {
        return;
    }

    const auto& node = get_node();
    const auto& node_users = node.get_users();
    const bool has_skip_or_crop_user = std::any_of(node_users.begin(), node_users.end(), [](const program_node* u) {
        return (u->is_type<reorder>() && u->can_be_optimized() && u->is_runtime_skippable()) ||
               u->is_type<crop>();
    });
    bool any_dynamic_shape_root = false;
    for (size_t r = 0; r < _num_shape_roots; ++r) {
        if (_shape_roots[r] != nullptr && _shape_roots[r]->is_dynamic()) {
            any_dynamic_shape_root = true;
            break;
        }
    }
    _can_memoize_shape_subgraph =
        _value_purely_from_shapes &&
        _num_shape_roots > 0 &&
        any_dynamic_shape_root &&
        (node.is_type<shape_of>() || node.is_in_shape_of_subgraph()) &&
        !is_output() &&
        !is_input() &&
        !is_constant() &&
        !has_inner_networks() &&
        !node.get_program().is_body_program() &&
        !node.is_runtime_skippable() &&
        !_node_output_layout.data_padding.is_dynamic() &&
        !_has_skippable_concat_user &&
        !has_skip_or_crop_user;

    if (!is_dynamic()) {
        return;
    }

    _output_layout_shape_roots.fill(nullptr);
    _num_output_layout_shape_roots = 0;
    _all_shape_infer_deps_const = true;

    const bool op_allows_output_layout_cache =
        !_has_non_constant_weights &&
        !has_inner_networks() &&
        !node.is_in_shape_of_subgraph() &&
        !node.get_primitive()->is_shape_of_subgraph_root &&
        !node.is_type<read_value>() &&
        !node.is_type<assign>() &&
        !node.is_type<kv_cache>() &&
        !node.is_type<stateless_kv>() &&
        !node.is_type<paged_attention>() &&
        !node.is_type<loop>() &&
        !node.is_type<condition>() &&
        !node.is_type<non_max_suppression>() &&
        !node.is_type<shape_of>();

    bool all_shape_deps_pure = op_allows_output_layout_cache;
    const bool is_slice_node = node.is_type<slice>();
    if (all_shape_deps_pure) {
        for (const auto& dep_idx : _shape_infer_deps) {
            if (dep_idx >= _deps.size() || node.is_fused_dep(dep_idx) || (is_slice_node && dep_idx == 0)) {
                continue;
            }
            const auto* dep_inst = _deps[dep_idx].first;
            if (dep_inst == nullptr || !dep_inst->_value_purely_from_shapes) {
                all_shape_deps_pure = false;
                break;
            }
            if (!dep_inst->get_node().is_type<data>()) {
                _all_shape_infer_deps_const = false;
            }
            for (size_t r = 0; r < dep_inst->_num_shape_roots; ++r) {
                const auto* root = dep_inst->_shape_roots[r];
                bool exists = false;
                for (size_t k = 0; k < _num_output_layout_shape_roots; ++k) {
                    if (_output_layout_shape_roots[k] == root) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    if (_num_output_layout_shape_roots >= kMaxShapeRoots) {
                        all_shape_deps_pure = false;
                        break;
                    }
                    _output_layout_shape_roots[_num_output_layout_shape_roots++] = root;
                }
            }
            if (!all_shape_deps_pure) {
                break;
            }
        }
    }
    _can_cache_output_layouts = all_shape_deps_pure;
    if (!all_shape_deps_pure) {
        _all_shape_infer_deps_const = false;
    }
    if (_can_cache_output_layouts) {
        _const_memory_deps = node.get_const_memory_deps();
        if (_all_shape_infer_deps_const) {
            _impl_params->memory_deps = _const_memory_deps;
        }
    }

    if (!has_inner_networks() && !node.is_type<read_value>() && !node.is_type<kv_cache>() && !node.is_type<stateless_kv>()) {
        bool all_crops_cacheable = true;
        for (auto* u : get_user_insts()) {
            if (!u->get_node().is_type<crop>() || !u->get_node().can_be_optimized()) {
                continue;
            }
            if (!u->is_dynamic() || !u->_can_cache_output_layouts || !u->_all_shape_infer_deps_const ||
                u->_deps.empty() || u->_deps[0].first != this ||
                !u->_impl_params->fused_desc.empty() || u->_has_skippable_concat_user ||
                !std::all_of(u->_deps.begin() + 1, u->_deps.end(), [](const auto& d) { return !d.first->is_dynamic(); })) {
                all_crops_cacheable = false;
                break;
            }
            const auto& crop_users = u->get_user_insts();
            primitive_inst* r = (crop_users.size() == 1 && crop_users.front()->get_node().is_type<reshape>())
                                    ? crop_users.front()
                                    : nullptr;
            if (r != nullptr) {
                if (!r->is_dynamic() || !r->_can_cache_output_layouts || !r->_all_shape_infer_deps_const ||
                    r->_deps.empty() || r->_deps[0].first != u ||
                    !r->_impl_params->fused_desc.empty() || r->_has_skippable_concat_user ||
                    !std::all_of(r->_deps.begin() + 1, r->_deps.end(), [](const auto& d) { return !d.first->is_dynamic(); })) {
                    all_crops_cacheable = false;
                    break;
                }
            }
            _in_place_crop_users.push_back(InPlaceCropUserDesc{u, r});
        }
        if (all_crops_cacheable && !_in_place_crop_users.empty()) {
            _can_use_in_place_crop_cache = true;
        } else {
            _in_place_crop_users.clear();
        }
    }

    static constexpr size_t kDefaultOutputReclaimMinSize = 32ULL * 1024 * 1024;
    static constexpr size_t kLargeDiscreteGpuVramThreshold = 32ULL << 30;
    static constexpr size_t kLargeDiscreteGpuReclaimMinSize = 512ULL * 1024 * 1024;
    _cached_reclaim_min_size = get_config().get_output_reclaim_min_size();
    if (_cached_reclaim_min_size == kDefaultOutputReclaimMinSize) {
        const auto& dev_info = get_network().get_engine().get_device_info();
        if (dev_info.dev_type == device_type::discrete_gpu &&
            dev_info.max_global_mem_size >= kLargeDiscreteGpuVramThreshold) {
            _cached_reclaim_min_size = kLargeDiscreteGpuReclaimMinSize;
        }
    }

    if (is_input() || is_output() || is_constant() || has_inner_networks() ||
        node.is_type<input_layout>() || node.is_type<stateless_kv>() || node.is_type<kv_cache>() ||
        node.is_type<read_value>() || node.is_type<assign>() || node.is_type<mutable_data>() ||
        node.is_type<concatenation>() || node.is_type<crop>() || node.is_runtime_skippable() ||
        dynamic_cast<const memory_state::variable*>(this) != nullptr ||
        _node_output_layout.data_padding.is_dynamic() || _has_skippable_concat_user || _has_non_constant_weights) {
        return;
    }

    if (node.get_preferred_impl_type() == impl_types::onednn &&
        onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(node) != -1) {
        return;
    }

    const auto& users = get_user_insts();
    if (users.size() == 1 && users.front()->get_node().is_type<permute>() && users.front()->get_node().is_runtime_skippable()) {
        return;
    }

    // Exclude any single-user chain that can reach a network output (remote tensor / ext_block zero-copy paths).
    const primitive_inst* cursor = this;
    while (cursor->get_user_insts().size() == 1) {
        const auto* next = cursor->get_user_insts().front();
        if (next->is_output()) {
            return;
        }
        const auto& next_node = next->get_node();
        if (!next_node.can_be_optimized() && !next_node.is_runtime_skippable() &&
            !(next_node.is_type<crop>() && next_node.as<crop>().can_runtime_contiguous_subbuffer())) {
            break;
        }
        cursor = next;
    }

    auto collect_fc_outer_deps = [&](const primitive_inst* fc_inst) {
        for (const auto& fd : fc_inst->get_node().get_fused_primitives()) {
            if (fd.has_outer_dep()) {
                const auto start_idx = static_cast<size_t>(fd.outer_dep_start_idx);
                const auto end_idx = start_idx + fd.total_num_deps - 1;
                for (size_t idx = start_idx; idx < end_idx && idx < fc_inst->_deps.size(); ++idx) {
                    _fc_outer_deps_for_realloc_cache.push_back(fc_inst->_deps[idx]);
                }
            }
        }
    };

    if (node.type()->has_fake_alignment()) {
        collect_fc_outer_deps(this);
    }

    for (auto* user : users) {
        if (node.is_type<rms>() && user->get_node().is_type<reshape>() && user->can_be_optimized() &&
            user->get_user_insts().size() == 1 && user->get_user_insts().front()->get_node().is_type<fully_connected>() &&
            user->get_user_insts().front()->is_dynamic()) {
            _can_use_realloc_outputs_cache = false;
            return;
        }
        if (user->get_node().is_type<fully_connected>() && user->is_dynamic()) {
            if (user->_has_non_constant_weights) {
                return;
            }
            bool is_fused_dep = false;
            for (const auto& p : user->get_node().get_fused_primitives()) {
                if (p.has_outer_dep()) {
                    const auto start_idx = static_cast<size_t>(p.outer_dep_start_idx);
                    const auto end_idx = start_idx + p.total_num_deps - 1;
                    for (size_t idx = start_idx; idx < end_idx; ++idx) {
                        if (user->get_node().get_dependency(idx).id() == id()) {
                            is_fused_dep = true;
                            break;
                        }
                    }
                }
                if (is_fused_dep) {
                    break;
                }
            }
            if (is_fused_dep) {
                _fc_users_where_this_is_fused_dep.push_back(user);
            }
            if (!user->_deps.empty() && user->_deps[0].first == this) {
                for (const auto& fd : user->get_node().get_fused_primitives()) {
                    if (!fd.has_outer_dep()) {
                        continue;
                    }
                    const auto start_idx = static_cast<size_t>(fd.outer_dep_start_idx);
                    const auto end_idx = start_idx + fd.total_num_deps - 1;
                    for (size_t idx = start_idx; idx < end_idx && idx < user->_deps.size(); ++idx) {
                        const auto& d = user->_deps[idx];
                        if (d.first == nullptr) {
                            _can_use_realloc_outputs_cache = false;
                            return;
                        }
                        if (!d.first->is_dynamic()) {
                            continue;
                        }
                        if (_exec_order_idx == SIZE_MAX || d.first->_exec_order_idx == SIZE_MAX) {
                            _can_use_realloc_outputs_cache = false;
                            return;
                        }
                        if (d.first->_exec_order_idx >= _exec_order_idx) {
                            if (d.first == this) {
                                continue;
                            }
                            const bool directly_depends_on_this = std::any_of(
                                d.first->_deps.begin(),
                                d.first->_deps.end(),
                                [this](const auto& dep) { return dep.first == this; });
                            const bool all_dyn_deps_are_this =
                                !d.first->_has_non_constant_weights &&
                                std::all_of(d.first->_deps.begin(), d.first->_deps.end(), [this](const auto& dep) {
                                    return dep.first == this || !dep.first->is_dynamic();
                                });
                            if (directly_depends_on_this && all_dyn_deps_are_this) {
                                continue;
                            }
                            _can_use_realloc_outputs_cache = false;
                            return;
                        }
                        _fc_outer_deps_for_realloc_cache.push_back(d);
                    }
                }
            }
        }
    }

    _can_use_realloc_outputs_cache = true;
}

primitive_inst::primitive_inst(network& network)
    : _network(network),
      _node(nullptr),
      _impl_params(std::make_unique<kernel_impl_params>()),
      _impl(nullptr),
      _outputs({}),
      _reordered_weights_cache(network.get_weights_cache_capacity()),
      _mem_allocated(false),
      _type(nullptr) {}

primitive_inst::primitive_inst(network& network, const program_node& node, bool allocate_memory)
    : _network(network),
      _node(&node),
      _node_output_layout(node.get_output_layout()),
      _use_shared_kernels(node.get_program().get_config().get_enable_kernels_reuse()),
      _impl_params(node.get_kernel_impl_params()),
      _impl(node.get_selected_impl() ? node.get_selected_impl()->clone() : nullptr),
      _runtime_memory_dependencies(&node.get_memory_dependencies()),
      _outputs({}),
      _reordered_weights_cache(network.get_weights_cache_capacity()),
      _is_dynamic(node.is_dynamic()),
      _type(node.type()),
      _id(node.id()),
      _org_id(node.get_org_primitive_id()),
      _is_input(node.is_input()),
      _is_output(node.is_output()),
      _inputs_memory_count(node.get_inputs_count()),
      _outputs_memory_count(node.get_outputs_count()),
      _fused_mem_count(node.get_fused_inputs_count()),
      _fused_mem_offset((_fused_mem_count > 0 && node.get_first_fused_dep_idx() > 0) ? static_cast<uint64_t>(node.get_first_fused_dep_idx()) : 0),
      _can_be_optimized(node.can_be_optimized()),
      _can_share_buffer(node.can_share_buffer()),
      _is_constant(node.is_constant()),
      _needs_completion_event(is_any_user_cpu(node.get_users()) || node.is_output() || node.is_shape_infer_dep()) {
    // When dynamic shape node has huge upper boundary which causes bigger mem size than system max allocable mem size, do not allocate in build time.
    auto output_layout = node.get_output_layout();
    auto& engine = network.get_engine();
    if (allocate_memory && node.is_dynamic() && (!engine.check_allocatable(output_layout, engine.get_lockable_preferred_memory_allocation_type(false)))) {
        allocate_memory = false;
    }
    _mem_allocated = allocate_memory;
    if (!_mem_allocated && (node.is_dynamic() && _outputs_memory_count > 1)) {
        auto available_allocate_memory = [&](std::vector<cldnn::layout>& layouts) -> bool {
            return std::any_of(layouts.begin(), layouts.end(), [](auto& l) {
                return l.is_static();
            });
        };
        allocate_memory = _mem_allocated = available_allocate_memory(_impl_params->output_layouts);
    }
    if (allocate_memory && node.is_type<stateless_kv>()) {
        allocate_memory = _mem_allocated = false;
    }
    if (allocate_memory && node.is_output() && node.is_type<reorder>()) {
        if (const auto [prev_node, prev_idx] = node.get_dependency_with_port(0); prev_node->is_type<stateless_kv>() && prev_idx == 0) {
            allocate_memory = _mem_allocated = false;
        }
    }


    if (allocate_memory) {
        // In case when output is mutable_data primitive, and other users dependencies are only used for
        // synchronization, The output memory of such primitive will be fused with mutable_data
        auto users = node.get_users();
        auto user_count = users.size();
        uint32_t mutable_data_count = 0;
        for (auto& user : users) {
            // Get mutable_data nodes count from nodes users
            if (user->is_type<mutable_data>()) {
                mutable_data_count++;
            }
        }

        if (auto reused_eltwmem_idx = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(node); reused_eltwmem_idx != -1) {
            // sum post-op can use the input buffer as the output buffer
            const auto [eltw_node_ptr, eltw_dep_port] = node.get_dependency_with_port(reused_eltwmem_idx);
            auto& eltw_node = *eltw_node_ptr;
            const auto& eltw_inst = _network.get_primitive(eltw_node.id());
            if (eltw_node.is_type<input_layout>() && !eltw_inst->outputs_allocated()) {
                auto eltw_mem = _network.get_engine().allocate_memory(eltw_node.get_output_layout(),
                                                                      _network.get_engine().get_preferred_memory_allocation_type(),
                                                                      /*reset*/ false);
                eltw_inst->set_output_memory(eltw_mem, /*check*/ false);
            }
            auto& eltw_mem = eltw_inst->output_memory(static_cast<size_t>(eltw_dep_port));
            auto new_mem = eltw_mem.get_engine()->reinterpret_buffer(eltw_mem, node.get_output_layout());
            _outputs.push_back(new_mem);
        } else {
            // TODO: Remove WA for arg_max_min node.
            // For now it's required to handle the case when only second output of TopK primitive is used in plugin,
            // but kernels always write both outputs to the same memory object which leads to wrong result.
            if (user_count == 1 && mutable_data_count == 1 && !node.is_type<arg_max_min>() && !node.is_type<experimental_detectron_roi_feature_extractor>()) {
                for (const auto& user : node.get_users()) {
                    if (user->is_type<mutable_data>()) {
                        _outputs[0] = user->as<mutable_data>().get_attached_memory_ptr();
                    }
                }
            } else {
                _outputs = allocate_outputs();
            }
        }
    }
    if (_node) {
        GPU_DEBUG_TRACE_DETAIL << get_node().type()->to_string(*_node) << "\n";
    }
    _impls_factory = std::make_shared<ImplementationsFactory>(_node);
    _impl_params->strm = get_network().get_stream_ptr();
    for (size_t i = 0; i < get_node().get_output_layouts().size(); ++i) {
        if (_outputs.size() > i) {
            _max_output_layout_count.push_back(_outputs[i] ? _outputs[i]->get_layout().get_linear_size() : 0);
        } else {
            _outputs.push_back(nullptr);
            _max_output_layout_count.push_back(0);
        }
    }
    OPENVINO_ASSERT(_outputs.size() == get_node().get_output_layouts().size());
    OPENVINO_ASSERT(_max_output_layout_count.size() == get_node().get_output_layouts().size());

    _has_non_constant_weights = has_non_constant_weights(node);
    const auto& node_deps = node.get_dependencies();
    _dynamic_dep_indices.reserve(node_deps.size());
    for (size_t i = 0; i < node_deps.size(); ++i) {
        if (!node_deps[i].first->is_type<data>()) {
            _dynamic_dep_indices.push_back(i);
        }
    }

    _shape_infer_deps = node.get_shape_infer_dependencies();
    bool all_shape_infer_deps_const = true;
    const bool is_slice_node = node.is_type<slice>();
    for (const auto& dep_idx : _shape_infer_deps) {
        if (dep_idx >= node.get_dependencies().size() || node.is_fused_dep(dep_idx) || (is_slice_node && dep_idx == 0)) {
            continue;
        }
        if (!node.get_dependency(dep_idx).is_type<data>()) {
            all_shape_infer_deps_const = false;
            break;
        }
    }
    _all_shape_infer_deps_const = all_shape_infer_deps_const;
    _can_cache_output_layouts = all_shape_infer_deps_const &&
                                !_has_non_constant_weights &&
                                !node.is_in_shape_of_subgraph() &&
                                !node.get_primitive()->is_shape_of_subgraph_root &&
                                !node.is_type<read_value>() &&
                                !node.is_type<assign>() &&
                                !node.is_type<kv_cache>() &&
                                !node.is_type<stateless_kv>() &&
                                !node.is_type<paged_attention>() &&
                                !node.is_type<loop>() &&
                                !node.is_type<condition>() &&
                                !node.is_type<non_max_suppression>() &&
                                !node.is_type<shape_of>();
    if (_can_cache_output_layouts) {
        _const_memory_deps = node.get_const_memory_deps();
        _impl_params->memory_deps = _const_memory_deps;
    }

    const auto& node_users = node.get_users();
    _has_skippable_concat_user = (node_users.size() == 1 &&
                                  node_users.front()->is_type<concatenation>() &&
                                  node_users.front()->can_be_optimized() &&
                                  node_users.front()->is_runtime_skippable());

    const bool self_has_skip_or_pad = node.is_type<read_value>() ||
                                      node.is_type<kv_cache>() ||
                                      node.is_type<gather>() ||
                                      (node.is_type<crop>() && node.as<crop>().can_runtime_contiguous_subbuffer()) ||
                                      (node.is_runtime_skippable() &&
                                       (node.is_type<permute>() ||
                                        node.is_type<strided_slice>() ||
                                        node.is_type<broadcast>() ||
                                        node.is_type<scatter_update>() ||
                                        node.is_type<scatter_elements_update>() ||
                                        node.is_type<scatter_nd_update>() ||
                                        node.is_type<lora>() ||
                                        node.is_type<resample>()));
    const bool user_has_skip_or_pad = std::any_of(node_users.begin(), node_users.end(), [](const program_node* u) {
        return (u->is_type<reorder>() && u->can_be_optimized() && u->is_runtime_skippable()) ||
               u->is_type<crop>();
    });
    _has_runtime_skip_or_pad_ops = self_has_skip_or_pad || user_has_skip_or_pad;
    _never_uses_async_compilation = !node.is_type<fully_connected>() &&
                                    !node.is_type<gemm>() &&
                                    !node.is_type<convolution>() &&
                                    !node.is_type<concatenation>() &&
                                    !node.is_type<softmax>();
    _needs_fusion_check = _is_dynamic &&
                          std::any_of(_impl_params->fused_desc.begin(),
                                      _impl_params->fused_desc.end(),
                                      [](const fused_primitive_desc& fd) {
                                          return !fd.is_type<reorder>() && !fd.is_type<quantize>() && !fd.is_type<dynamic_quantize>();
                                      });
    {
        std::unordered_set<const program_node*> visited_reset_users;
        _may_need_reset_output_memory = has_resettable_user_recursive(node, visited_reset_users);
    }
}

memory::ptr primitive_inst::allocate_internal_buffer(const layout& layout,
                                                     size_t idx,
                                                     bool reset,
                                                     bool lockable,
                                                     bool shareable,
                                                     memory* curr_memory) {
    const bool has_non_allocated_output = std::any_of(_outputs.begin(), _outputs.end(), [](const auto& output) {
        return output == nullptr;
    });
    if (_impl == nullptr || _outputs.empty() || has_non_allocated_output) {
        return nullptr;
    }

    auto is_device_alloc = [](allocation_type type) {
        return type == allocation_type::usm_device || type == allocation_type::cl_mem;
    };

    auto device_mem_acc = [&](size_t a, std::pair<primitive_inst*, int32_t> b) {
        if (!b.first->mem_allocated()) {
            return a;
        }
        auto res = a;
        for (size_t i = 0; i < b.first->outputs_memory_count(); ++i) {
            if (is_device_alloc(b.first->output_memory(i).get_allocation_type())) {
                res += b.first->output_memory(i).size();
            }
        }
        return res;
    };

    auto& engine = get_network().get_engine();
    bool input_device_mem = false;

    // NOTE: Currently the ocl driver aborts at runtime when there are layers using device memory close to max size within multiple streams.
    // Decided the limitation as 85 % empirically, but still it needs further investigation.
    std::vector<std::pair<primitive_inst*, int32_t>> fallback_deps;
    if (_deps.empty() && !get_node().get_dependencies().empty()) {
        fallback_deps = get_network().get_primitives(get_node().get_dependencies());
    }
    const auto& inst_deps = !_deps.empty() ? _deps : fallback_deps;

    auto total_device_mem_size = std::accumulate(inst_deps.begin(), inst_deps.end(), size_t(0), device_mem_acc);
    for (const auto& output : _outputs) {
        if (is_device_alloc(output->get_allocation_type())) {
            total_device_mem_size += output->size();
        }
    }

    int64_t available_device_mem_size = engine.get_device_info().max_global_mem_size - total_device_mem_size;
    // TODO: check if this logic is needed
    // check if there is any device mem input or output
    if (engine.supports_allocation(allocation_type::usm_device)) {
        for (const auto& dep : inst_deps) {
            const auto dep_port = static_cast<size_t>(std::max<int32_t>(0, dep.second));
            if (dep.first->outputs_memory_count() > dep_port && dep.first->output_memory_ptr(dep_port) &&
                is_device_alloc(dep.first->output_memory_ptr(dep_port)->get_allocation_type())) {
                input_device_mem = true;
                break;
            }
        }
        if (!input_device_mem) {
            for (const auto& output : _outputs) {
                if (output && is_device_alloc(output->get_allocation_type())) {
                    input_device_mem = true;
                    break;
                }
            }
        }
    }
    // allocate intermediate memory for the updated layout of buffer
    auto alloc_type = allocation_type::unknown;
    GPU_DEBUG_LOG << "[" << get_node().id() << ": internal buf " << idx << "] " << layout.to_short_string() << " lockable=" << lockable << std::endl;
    if (available_device_mem_size - (int64_t)layout.bytes_count() >= 0 && (input_device_mem || get_node().get_preferred_impl_type() == impl_types::onednn) &&
        !lockable) {
        // scratchpad memory type enforces to device mem.
        GPU_DEBUG_LOG << " input is device mem and available device mem size (" << available_device_mem_size << ") > requested memory (" << layout.bytes_count()
                      << " )" << std::endl;
        alloc_type = engine.get_preferred_memory_allocation_type();
    } else {
        GPU_DEBUG_LOG << " input is not device mem or available device mem size (" << available_device_mem_size << ") <= requested memory ("
                      << layout.bytes_count() << " )" << std::endl;
        alloc_type = engine.get_lockable_preferred_memory_allocation_type();
    }
    GPU_DEBUG_LOG << "=> allocate to " << alloc_type << std::endl;

    auto ret_mem = get_memory_from_pool(get_network().get_engine(),
                                        get_network_id(),
                                        get_network().get_memory_pool(),
                                        *_node,
                                        layout,
                                        alloc_type,
                                        shareable,
                                        _runtime_memory_dependencies,
                                        reset,
                                        curr_memory);
    GPU_DEBUG_LOG << " [" << get_network().get_id() << ":" << get_node().id() << ": internal buf " << idx << "] " << alloc_type << " " << ret_mem->buffer_ptr()
                  << std::endl;
    return ret_mem;
}

void primitive_inst::allocate_internal_buffers(bool reset) {
    const bool has_non_allocated_output = std::any_of(_outputs.begin(), _outputs.end(), [](const auto& output) { return output == nullptr; });
    if (_impl == nullptr || _outputs.empty() || has_non_allocated_output) {
        return;
    }
    const auto& buffer_descs = _impl->get_internal_buffer_descs(*_impl_params);
    if (buffer_descs.empty()) {
        return;
    }

    // allocate intermediate memory for the updated layout of buffer
    std::vector<memory::ptr> intermediates_memory;
    _max_intermediates_memory_sizes.clear();
    _intermediates_lockable_cache.clear();
    _intermediates_device_cache.clear();
    for (size_t i = 0; i < buffer_descs.size(); ++i) {
        if (buffer_descs[i].m_layout.get_linear_size() == 0) {
            continue;
        }
        auto mem = allocate_internal_buffer(buffer_descs[i].m_layout, i, reset, buffer_descs[i].m_lockable, buffer_descs[i].m_shareable, nullptr);
        const size_t slot_idx = intermediates_memory.size();
        intermediates_memory.push_back(mem);
        _max_intermediates_memory_sizes.push_back(mem->size());

        auto& cache_vec = buffer_descs[i].m_lockable ? _intermediates_lockable_cache : _intermediates_device_cache;
        if (cache_vec.size() <= slot_idx) {
            cache_vec.resize(slot_idx + 1);
        }
        const auto alloc_type = mem->get_allocation_type();
        if (alloc_type != allocation_type::unknown &&
            ((buffer_descs[i].m_lockable && alloc_type != allocation_type::usm_device) ||
             (!buffer_descs[i].m_lockable && alloc_type != allocation_type::usm_host))) {
            cache_vec[slot_idx] = IntermediateBufferCacheEntry{mem, mem, mem->size()};
        }
    }
    _intermediates_memory = std::move(intermediates_memory);
}

void primitive_inst::update_weights() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("update_weights: " + id()));
    GPU_DEBUG_PROFILED_STAGE(instrumentation::pipeline_stage::update_weights);
    if (!_impl) {
        return;
    }

    bool weightable_node = get_node().is_type<fully_connected>() || get_node().is_type<convolution>() || get_node().is_type<deconvolution>();
    if (!weightable_node) {
        return;
    }

    auto& engine = get_network().get_engine();
    auto reorder_kernel_params = _impl->get_weights_reorder_kernel_params();

    if (reorder_kernel_params) {
        reorder_kernel_params->prog = get_network().get_program().get();
    }

    auto weights_idx = get_node().get_primitive()->input.size();
    const bool constant_weights = !has_non_constant_weights(get_node());
    auto original_weights_memory = dep_memory_ptr(weights_idx);
    const auto& original_layout = original_weights_memory->get_layout();

    if (!reorder_kernel_params) {
        // If kernel doesn't says that it doesn't require weights reorder, but weights were reordered previously, then
        // incorrect memory buffer may be assigned, so reset cached weights for such case
        _reordered_weights_cache.add(original_layout, original_weights_memory);
        _impl_params->weights_layout = optional_layout(original_layout);
        GPU_DEBUG_TRACE_DETAIL << id() << ": add original weights memory " << original_layout.to_short_string() << " to weights cache; "
                               << "cache_size=" << _reordered_weights_cache.size() << "/" << _reordered_weights_cache.capacity() << std::endl;
    } else {
        // Set original partial shape, because it may be lost during kernel_selector::weights_tensor -> layout conversion
        auto expected_layout = reorder_kernel_params->get_output_layout().clone_with_other_shape(original_layout.get_partial_shape());
        _impl_params->weights_layout = optional_layout(expected_layout);

        auto cached_weights_memory = _reordered_weights_cache.get(expected_layout);
        if (constant_weights && cached_weights_memory &&
            // WA: for custom format, we need to check traits to know what it really represents
            (expected_layout.format != cldnn::format::custom || expected_layout.format.traits() == cached_weights_memory->get_layout().format.traits()) &&
            (!requires_imad_isv4_padding_initialization(expected_layout) || !engine.is_the_same_buffer(*cached_weights_memory, *original_weights_memory))) {
            GPU_DEBUG_PROFILED_STAGE_CACHE_HIT(true);
            GPU_DEBUG_TRACE_DETAIL << id() << ": reuse weights for " << expected_layout.to_short_string() << std::endl;
            return;
        }
        if (original_layout.compatible(expected_layout) && !requires_imad_isv4_padding_initialization(expected_layout)) {
            GPU_DEBUG_PROFILED_STAGE_CACHE_HIT(true);
            GPU_DEBUG_TRACE_DETAIL << id() << ": reinterpret original weights memory from " << original_layout.to_short_string() << " to "
                                   << expected_layout.to_short_string() << std::endl;
            _reordered_weights_cache.add(expected_layout, engine.reinterpret_buffer(*original_weights_memory, expected_layout));
            return;
        }
        GPU_DEBUG_PROFILED_STAGE_CACHE_HIT(false);
        auto& cache = get_network().get_program()->get_implementations_cache();
        auto reorder_inst = std::make_shared<cldnn::reorder_inst>(get_network());

        if (auto cached_impl = cache.get(*reorder_kernel_params)) {
            GPU_DEBUG_TRACE_DETAIL << id() << ": reorder weights (cached) from " << original_layout.to_short_string() << " to "
                                   << expected_layout.to_short_string() << std::endl;
            reorder_inst->set_impl(cached_impl->clone());
        } else {
            GPU_DEBUG_TRACE_DETAIL << id() << ": reorder weights from " << original_layout.to_short_string() << " to " << expected_layout.to_short_string()
                                   << std::endl;

            auto impl_type = (reorder_kernel_params->get_output_layout(0).format == format::custom) ? impl_types::onednn : impl_types::ocl;
            auto factory = reorder::type_id()->get_best_impl(impl_type, shape_types::static_shape);
            auto reorder_impl = factory->create(*reorder_kernel_params);
            if (impl_type == impl_types::ocl) {
                auto& kernels_cache = get_network().get_program()->get_kernels_cache();
                auto kernels = kernels_cache.compile(*reorder_kernel_params, reorder_impl->get_kernels_source());
                OPENVINO_ASSERT(kernels.size() == 1, "[GPU] Expected number of compiled kernels is 1, but got ", kernels.size());
                reorder_impl->set_kernels(kernels);
                reorder_impl->can_share_kernels = _use_shared_kernels;
            }

            reorder_inst->set_impl(reorder_impl->clone());

            cache.add(*reorder_kernel_params, reorder_impl->clone());
            get_network().get_program()->add_static_impl_type(reorder_kernel_params->desc->type);
        }

        auto& stream = get_network().get_stream();

        memory::ptr weights_memory = cached_weights_memory;
        if (!weights_memory && _reordered_weights_cache.is_full()) {
            weights_memory = _reordered_weights_cache.get_lru_element().second;
        }
        const bool can_reuse =
            weights_memory && weights_memory->size() >= expected_layout.bytes_count() && weights_memory->buffer_ptr() != original_weights_memory->buffer_ptr();

        if (can_reuse) {
            GPU_DEBUG_TRACE_DETAIL << id() << ": reuse weights memory for new layout " << expected_layout.to_short_string() << std::endl;
            weights_memory = engine.reinterpret_buffer(*weights_memory, expected_layout);
        } else {
            GPU_DEBUG_TRACE_DETAIL << id() << ": allocate weights memory" << std::endl;
            auto alloc_type = engine.get_preferred_memory_allocation_type();
            weights_memory = engine.allocate_memory(expected_layout, alloc_type);
        }

        _reordered_weights_cache.add(expected_layout, weights_memory);
        GPU_DEBUG_TRACE_DETAIL << id() << ": update weights cache: " << expected_layout.to_short_string() << " cache_size=" << _reordered_weights_cache.size()
                               << "/" << _reordered_weights_cache.capacity() << std::endl;

        kernel_arguments_data args;
        args.inputs.push_back(original_weights_memory);
        args.outputs.push_back(weights_memory);

        auto* reorder_impl = reorder_inst->get_impl();
        reorder_impl->set_arguments(*reorder_inst, args);
        std::vector<event::ptr> reorder_events;
        if (!constant_weights) {
            const auto weights_event = _deps[weights_idx].first->get_impl_params()->out_event;
            if (weights_event) {
                reorder_events.push_back(weights_event);
            }
        }
        add_dep_event(reorder_impl->execute(reorder_events, *reorder_inst));

        GPU_DEBUG_IF(!get_config().get_dump_profiling_data_path().empty() || !get_config().get_average_counters().empty()) {
            stream.wait_for_events(_impl_params->dep_events);
        }

        return;
    }

    GPU_DEBUG_PROFILED_STAGE_CACHE_HIT(true);
}

static bool user_requesting_mem_reuse_false(const program_node& node) {
    const auto& users = node.get_users();
    return std::any_of(users.begin(), users.end(), [](const auto& user) {
        if ((user->get_selected_impl() != nullptr) && (!user->get_selected_impl()->can_reuse_memory)) {
            return true;
        }
        if (user->get_selected_impl() == nullptr) {
            if (user->is_dynamic()) {
                return true;
            }
            if (user_requesting_mem_reuse_false(*user)) {
                return true;
            }
        }
        return false;
    });
}

memory::ptr primitive_inst::allocate_output(engine& _engine,
                                            memory_pool& pool,
                                            const program_node& node,
                                            const kernel_impl_params& impl_params,
                                            const memory_restricter<uint32_t>& memory_dependencies,
                                            uint32_t net_id,
                                            bool is_internal,
                                            size_t idx,
                                            bool reset,
                                            bool is_output_buffer,
                                            memory* curr_memory,
                                            bool runtime_alloc) {
    const auto& out_layout = impl_params.get_output_layout(idx);
    OPENVINO_ASSERT(out_layout.is_static() || out_layout.has_upper_bound(), "[GPU] Can't allocate output for dynamic layout");
    auto device_mem_acc = [&](size_t a, const cldnn::layout& l) {
        // Input shape may be dynamic is some cases (shape_of). It means that output shape of node doesn't depend on input shape
        // and out memory can be allocated on program build stage.
        if (l.is_static()) {
            return a + l.bytes_count();
        }

        return a;
    };

    const auto& device_info = _engine.get_device_info();
    auto layout = out_layout.clone_with_other_shape(out_layout.get_partial_shape().get_max_shape());
    bool usm_device_allocatable = true;
    const auto& total_device_input_mem_size = std::accumulate(impl_params.input_layouts.begin(), impl_params.input_layouts.end(), (uint64_t)0, device_mem_acc);
    if (total_device_input_mem_size > device_info.max_global_mem_size) {
        usm_device_allocatable = false;
    }

    bool reusable_across_network = (runtime_alloc && node.is_dynamic_output_layout()) || !user_requesting_mem_reuse_false(node);

    // Do not use memory pool for nodes from shape_of subgraphs, because such nodes mostly use CPU impls and may be executed in parallel with predecessors
    // GPU kernels and cause accuracy problems. This significantly improves performance (because provides an ability not to synchronize shape_of subgraphs
    // execution with other nodes) at the cost of tiny increase in memory consumption.
    if (node.is_in_shape_of_subgraph()) {
        reusable_across_network = false;
    }

    if (reusable_across_network && node.get_program().is_body_program() && is_output_buffer && runtime_alloc) {
        reusable_across_network = false;
    }

    // For outputs, cpu prim we want to have lockable alloc type
    // Also if the successor of a node is an cpu, then memory needs to be lockable.
    bool is_cpu = node.get_selected_impl() ? node.get_selected_impl()->is_cpu() : node.get_preferred_impl_type() == impl_types::cpu;

    auto total_output_bytes = layout.bytes_count();
    auto use_lockable_memory = (is_output_buffer && ov::intel_gpu::can_use_usm_host(_engine, total_output_bytes)) || is_cpu ||
                               has_any_cpu_user_not_shape_of(node.get_users()) || !_engine.supports_allocation(allocation_type::usm_device) ||
                               (node.is_shape_infer_dep() && device_info.dev_type == device_type::integrated_gpu);
    const auto& lockable_mem_type = _engine.get_lockable_preferred_memory_allocation_type(layout.format.is_image_2d());

    auto alloc_type = use_lockable_memory || !usm_device_allocatable ? lockable_mem_type : allocation_type::usm_device;

    if (is_internal) {
        bool is_reorder_weights = node.is_type<reorder>() && node.as<reorder>().get_primitive()->weights_reorder_params;
        if (node.can_be_optimized() || is_reorder_weights) {
            GPU_DEBUG_LOG << "[" << node.id() << ": output]" << std::endl;
            // Use usm_device memory for weights reordering when available.
            if (is_internal && is_reorder_weights && _engine.supports_allocation(allocation_type::usm_device)) {
                alloc_type = allocation_type::usm_device;
            }
            return get_memory_from_pool(_engine, net_id, pool, node, layout, alloc_type, false, memory_dependencies, reset, curr_memory);
        }
        if ((node.is_output() && is_reorder_weights) || (!node.is_output() && node.is_type<input_layout>())) {
            reset = false;
        }
        GPU_DEBUG_LOG << "[" << node.id() << ": constant]" << std::endl;
        return _engine.allocate_memory(layout, alloc_type, reset);
    }
    if (!node.can_share_buffer() || impl_params.can_be_optimized() || node.is_output()) {
        GPU_DEBUG_LOG << "[" << node.id() << ": output]" << std::endl;
        return _engine.allocate_memory(layout, alloc_type, reset);
    }
    return get_memory_from_pool(_engine, net_id, pool, node, layout, alloc_type, reusable_across_network, memory_dependencies, reset, curr_memory);
}

std::vector<memory::ptr> primitive_inst::allocate_outputs(kernel_impl_params* updated_params, bool reset_mem, bool runtime_alloc) {
    std::vector<memory::ptr> outputs;
    outputs.reserve(get_node().get_outputs_count());
    const auto& impl_params = updated_params != nullptr ? *updated_params : *_impl_params;
    const auto& out_layouts = impl_params.output_layouts;
    set_flag(ExecutionFlags::MEMORY_CHANGED);
    for (size_t i = 0; i < get_node().get_outputs_count(); ++i) {
        if (out_layouts[i].is_dynamic() && !out_layouts[i].has_upper_bound()) {
            outputs.push_back(memory::ptr());
        } else {
            auto* current_memory_ptr = _outputs.size() > i ? output_memory_ptr(i).get() : nullptr;
            auto is_output = is_output_buffer(this, runtime_alloc);

            outputs.push_back(allocate_output(get_network().get_engine(),
                                              get_network().get_memory_pool(),
                                              get_node(),
                                              impl_params,
                                              _runtime_memory_dependencies,
                                              get_network_id(),
                                              get_network().is_internal(),
                                              i,
                                              reset_mem,
                                              is_output,
                                              current_memory_ptr,
                                              runtime_alloc));
        }
    }
    return outputs;
}

std::vector<primitive_inst*> primitive_inst::build_exec_deps(const std::vector<std::pair<primitive_inst*, int32_t>>& deps) {
    std::vector<primitive_inst*> exec_deps;
    exec_deps.reserve(deps.size());
    for (const auto& dep : deps) {
        if (dep.first->get_impl() != nullptr || dep.first->is_dynamic()) {
            exec_deps.push_back(dep.first);
        }
    }

    return exec_deps;
}

std::string primitive_inst::generic_to_string(const program_node& node, const char* type_name) {
    auto node_info = node.desc_to_json();

    std::stringstream primitive_description;
    std::stringstream ss_inputs;

    for (size_t i = 0; i < node.get_dependencies().size(); ++i) {
        auto& in = node.get_dependency(i);
        ss_inputs << in.id();
        ss_inputs << ", count: " << in.get_output_layout().count();
        i != (node.get_dependencies().size() - 1) ? ss_inputs << ", " : ss_inputs << "";
    }

    json_composite generic_info;
    generic_info.add("type_name", type_name);
    generic_info.add("deps count", node.get_dependencies().size());
    generic_info.add("deps", ss_inputs.str());

    node_info->add("generic info", generic_info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

cldnn::network::ptr primitive_inst::get_unfused_subgraph() {
    GPU_DEBUG_TRACE_DETAIL << id() << ": Use unfused subgraph due to unexpected fusions\n";
    if (!_unfused_subgraph) {
        GPU_DEBUG_INFO << id() << ": [WARNING] Create unfused subgraph due to unexpected fusions\n";
        const auto has_primitive_id = [](std::vector<primitive_id> arr, const auto& target_pid) {
            return std::any_of(arr.cbegin(), arr.cend(), [&](const auto& pid) {
                return pid == target_pid;
            });
        };

        topology t;

        std::vector<primitive_id> added_prim_ids;
        std::vector<primitive_id> outer_dep_ids_with_port;  // added_prim_ids that is updated with port number. This contains original name without port
        // Add input primitives: constants are moved as is
        //   Any other primitive types are replaced with input_layout
        //   Name has postfix of port number for multi-port connection case (such as dynamic_quantization)
        auto prim_of_fused_node = _impl_params->desc->clone();
        size_t dep_idx = 0;
        for (const auto& dep : get_node().get_dependencies()) {
            cldnn::primitive_id dep_id = dep.first->id();

            // Update name to have port number as postfix
            auto port_dep_id = tag_port_number(dep_id, dep.second);

            // Update input primitive name of prim_of_fused_node
            if (dep_idx < prim_of_fused_node->dependencies().size()) {
                prim_of_fused_node->get_dependency(dep_idx) = {port_dep_id, 0};
            }

            GPU_DEBUG_TRACE_DETAIL << "  add primitive for outer_dep: " << port_dep_id << "\n";

            if (dep.first->is_type<data>()) {
                auto& data_node = dep.first->as<data>();
                // need to rename primitive ids of dependent data of the current fused nodes with those in the original primitive
                // mem field of original primitive can be nullified during transfer_memory_to_device pass, thus use mem from program_node
                data data_prim(port_dep_id, data_node.get_attached_memory_ptr());
                t.add(data_prim);
            } else {
                input_layout in_prim(port_dep_id, dep.first->get_output_layout(false, static_cast<size_t>(dep.second)));
                t.add(in_prim);
            }
            added_prim_ids.push_back(dep_id);
            outer_dep_ids_with_port.push_back(dep_id);
            dep_idx += 1;
        }

        // Create the primitive itself
        GPU_DEBUG_TRACE_DETAIL << "  add main primitive  " << prim_of_fused_node->id << "\n";
        for (auto& in : prim_of_fused_node->dependencies()) {
            GPU_DEBUG_TRACE_DETAIL << "    input" << in.idx << " - " << in.pid << "\n";
        }
        t.add_primitive(prim_of_fused_node);
        added_prim_ids.push_back(get_node().id());

        GPU_DEBUG_TRACE_DETAIL << "  Add fused primitives of " << get_node().id() << "\n";
        // Add primitives for fused-ops
        for (auto& fd : _impl_params->fused_desc) {
            auto prim = fd.desc->clone();
            for (size_t i = 0; i < prim->input.size(); i++) {
                auto& in = prim->input[i];
                // If dependency name is not found in current topology, we need to remap it
                // It may happen if dependency primitive has been fused into some previous primitive, e.g:
                // prim1 -> eltwise1 -> eltwise2
                //                        /
                //          prim2 -------/
                //
                //   fused_prim1 = prim1 + eltwise1
                //   fused_prim2 = prim2 + eltwise2
                //
                // from the names perspective fused graph will look as follows:
                //   prim1 -> prim2
                // And when we construct unfused subgraph for prim2, we take original eltwise2 primitive which expects eltwise1 primitive as input
                // which doesn't exist anymore in the graph
                // Thus we update dependency name used dependencies idx stored in fused descriptor.
                GPU_DEBUG_TRACE_DETAIL << "    input of prim " << prim->id << "  - idx" << i << "  " << in << std::endl;
                if (!has_primitive_id(added_prim_ids, in.pid)) {
                    if (fd.has_outer_dep()) {
                        auto dep_it = std::find_if(fd.deps.begin(), fd.deps.end(), [&](const std::pair<cldnn::primitive_id, size_t>& dep_info) {
                            return dep_info.second == i;
                        });
                        if (dep_it == fd.deps.end()) {
                            in = get_node().id();
                        } else {
                            auto k = std::distance(fd.deps.begin(), dep_it);
                            size_t dep_id = static_cast<size_t>(fd.outer_dep_start_idx) + static_cast<size_t>(k);
                            const auto& mapped_dep = get_node().get_dependency_with_port(dep_id);
                            in = input_info(mapped_dep.first->id(), mapped_dep.second);
                        }
                    } else {
                        in = get_node().id();
                    }
                }

                if (has_primitive_id(outer_dep_ids_with_port, in.pid)) {
                    in = tag_port_number(in.pid, in.idx);
                }

                GPU_DEBUG_TRACE_DETAIL << "    input of prim " << prim->id << "  - idx" << i << "  " << in << "\n";
            }
            GPU_DEBUG_TRACE_DETAIL << "  add fused_primitive " << prim->id << "\n";
            t.add_primitive(prim);
            added_prim_ids.push_back(prim->id);
        }

        ExecutionConfig subgraph_config{ov::intel_gpu::allow_static_input_reorder(true),
                                        ov::intel_gpu::allow_new_shape_infer(true),
                                        ov::enable_profiling(get_network().get_config().get_enable_profiling()),
                                        ov::intel_gpu::use_onednn(get_network().get_config().get_use_onednn())};
        auto prog = program::build_program(get_network().get_engine(),
                                           t,
                                           subgraph_config,
                                           get_network().get_program()->get_task_executor(),
                                           get_network().get_program()->get_compilation_context_ptr(),
                                           true,
                                           false);

        _unfused_subgraph = network::allocate_network(get_network().get_stream_ptr(), prog, true, get_network().is_primary_stream());
    }
    return _unfused_subgraph;
}

#define LOG_AND_RETURN_FALSE(node)                                                           \
    do {                                                                                     \
        GPU_DEBUG_TRACE_DETAIL << (node)->id() << " : it is an invalid fusion" << std::endl; \
        return false;                                                                        \
    } while (0)

bool primitive_inst::is_valid_fusion() const {
    if (!is_dynamic()) {
        return true;
    }

    const auto& fuse_descriptors = _impl_params->fused_desc;
    if (fuse_descriptors.empty()) {
        return true;
    }
    bool has_fused_eltwise_prims = false;
    for (const auto& fd : fuse_descriptors) {
        if (fd.is_type<eltwise>() || fd.is_type<activation>()) {
            has_fused_eltwise_prims = true;
        } else {
            if (fd.is_type<reorder>() || fd.is_type<quantize>() || fd.is_type<dynamic_quantize>()) {
                continue;
            }
            if (fd.is_type<swiglu>()) {
                OPENVINO_ASSERT(get_node().is_type<fully_connected>() && get_node().get_preferred_impl_type() == impl_types::ocl);
                if (!get_node().get_selected_impl()) {
                    LOG_AND_RETURN_FALSE(_node);
                }
                // TODO : support ref kernel too
                if (get_node().get_selected_impl()->get_kernel_name().find("fully_connected_gpu_bf_tiled") != std::string::npos) {
                    return true;
                }
                LOG_AND_RETURN_FALSE(_node);
            }

            OPENVINO_THROW("[GPU] Unsupported fused operation in dynamic shape: type=", fd.desc->type_string(), ", id=", fd.desc->id);
        }
    }

    if (!has_fused_eltwise_prims) {
        return true;
    }

    // GNK FCs have no other implementation to fall back to: if the impl rejects these runtime shapes (e.g. an epilogue
    // operand that needs broadcasting), run the fused chain as separate primitives.
    if (get_node().is_type<fully_connected>() && get_node().as<fully_connected>().get_primitive()->weights_layout == ov::intel_gpu::op::FcWeightsLayout::GNK &&
        (_impl == nullptr || _impl->m_manager == nullptr || !_impl->m_manager->support_shapes(*_impl_params))) {
        LOG_AND_RETURN_FALSE(_node);
    }

    if (get_node().is_type<fully_connected>() || get_node().is_type<gemm>() || get_node().is_type<convolution>()) {
        if (_impl_params->input_layouts[0].count() == 0 || _impl_params->input_layouts[1].count() == 0) {
            LOG_AND_RETURN_FALSE(_node);
        }
    }

    if (get_node().is_type<fully_connected>() && get_node().get_preferred_impl_type() == impl_types::ocl) {
        // TODO: Only fc_bf_tiled_kernel & ref kernel are verified for fused eltwise. To support more fc kernels for eltwise fusion
        if (!get_node().get_selected_impl()) {
            LOG_AND_RETURN_FALSE(_node);
        }
        // ternocl_int2 folds its fused chain into the GEMM epilogue itself.
        const auto& selected_kernel_name = get_node().get_selected_impl()->get_kernel_name();
        if (!data_type_traits::is_i8_u8(get_node().get_input_layout(0).data_type) &&
            (selected_kernel_name.find("fully_connected_gpu_bf_tiled") == std::string::npos) &&
            (selected_kernel_name.find("fully_connected_gpu_bfyx_ref") == std::string::npos) &&
            (selected_kernel_name != "ternocl_int2")) {
            LOG_AND_RETURN_FALSE(_node);
        }
    }

    const auto& out_pshape = (_use_unfused_subgraph && !get_flag(ExecutionFlags::SHAPE_CHANGED))
                                 ? _unfused_subgraph->get_primitive(get_node().id())->get_output_layout().get_partial_shape()
                                 : _impl_params->get_output_layout().get_partial_shape();
    for (const auto& fd : fuse_descriptors) {
        if (!fd.is_type<eltwise>() && !fd.is_type<activation>()) {
            continue;
        }
        auto outer_dep_idx = fd.outer_dep_start_idx;
        if (outer_dep_idx < 0) {  // no outer dep
            continue;
        }
        OPENVINO_ASSERT(fd.total_num_deps == 2, "[GPU] Unexpected count of dependencies in dynamic fusion for eltwise or activation");
        OPENVINO_ASSERT(outer_dep_idx < 0 || static_cast<int32_t>(_deps.size()) > outer_dep_idx, "[GPU] Invalid fused dependency idx");
        const auto& outer_dep = _deps[outer_dep_idx];
        const auto outer_dep_port = static_cast<size_t>(outer_dep.second);

        const auto& outer_dep_pshape = outer_dep.first->_impl_params->get_output_layout(outer_dep_port).get_partial_shape();
        auto merged_shape = out_pshape;
        bool can_broadcast = true;
        if (fd.is_type<eltwise>()) {
            can_broadcast = ov::PartialShape::broadcast_merge_into(merged_shape, outer_dep_pshape, fd.typed_desc<eltwise>()->broadcast_spec);
        }

#ifdef ENABLE_ONEDNN_FOR_GPU
        // WA for OneDNN binary add fusions: we need to broadcast batch dimension to avoid situation with
        // batch dimension mismatch in OneDNN tensor descriptors as follow:
        // * Gemm output shape: (b,f,y,x) -> OneDNN shape: (b*f,y,x)
        // * Gemm fused op shape: (1,f,y,x) -> OneDNN shape: (1*f,y,x)
        // If batch dimension of gemm output is not equal to 1, then OneDNN will not be able to broadcast fused op data
        // correctly and we need to do it manually
        if (get_node().is_type<gemm>() && get_node().get_preferred_impl_type() == impl_types::onednn) {
            const auto& gemm_layout = _impl_params->get_output_layout();
            const auto& data_layout = outer_dep.first->_impl_params->get_output_layout(outer_dep_port);
            auto gemm_dims = onednn::convert_tensor(gemm_layout.get_tensor(), cldnn::format::dimension(gemm_layout.format));
            auto data_dims = onednn::convert_tensor(data_layout.get_tensor(), cldnn::format::dimension(data_layout.format));

            if (gemm_dims[0] != data_dims[0] && gemm_dims[1] != 1) {
                LOG_AND_RETURN_FALSE(_node);
            }
        }
#endif

        // We check that broadcasting of extra input is possible and it doesn't change output shape. If it output shape is changed, then
        // some dimension of dep_pshape is greater than out_pshape
        if (!can_broadcast || merged_shape != out_pshape) {
            LOG_AND_RETURN_FALSE(_node);
        }
    }

    return true;
}

void primitive_inst::add_profiling_data(instrumentation::pipeline_stage stage, bool cache_hit, std::string memalloc_info, int64_t time, bool per_iter_mode) {
    instrumentation::perf_counter_key key{get_network().get_input_layouts(),
                                          _impl_params->input_layouts,
                                          _impl_params->output_layouts,
                                          get_implementation_name(),
                                          stage,
#ifdef GPU_DEBUG_CONFIG
                                          per_iter_mode ? get_network().get_current_iteration_num() : 0,
#else
                                          0,
#endif
                                          cache_hit,
                                          memalloc_info};

    auto hash = instrumentation::perf_counter_hash()(key);
    auto& d = _profiling_data[hash];
    if (_profiling_info.find(hash) == _profiling_info.end()) {
        _profiling_info.emplace(hash, key);
    }

    auto& total_time = std::get<0>(d);
    auto& total_iter = std::get<1>(d);
    total_time += time;
    total_iter++;
}

std::string primitive_inst::get_implementation_name() const {
    try {
        auto kernel_name = _impl ? _impl->get_kernel_name() : "";
        return !kernel_name.empty() ? kernel_name : "undef";
    } catch (...) {
    }

    return "undef";
}

ImplementationsFactory::ImplementationsFactory(const program_node* node)
    : m_node(node),
      m_available_impls(node->type()->get_supported_implementations(*node)),
      m_static_impls_cache(node->get_program().get_implementations_cache()) {
    if (node->get_selected_impl() && node->get_selected_impl()->is_dynamic()) {
        m_dynamic_impls_cache.emplace_back(node->get_selected_impl()->clone());
    }
}

std::shared_ptr<primitive_impl> ImplementationsFactory::get_primitive_impl_for_params(primitive_inst& inst,
                                                                                      const kernel_impl_params& params,
                                                                                      bool use_async_compilation) {
    // Managers are selected (shape type, support_shapes) with `params`; the impl is created from `create_params` if given.
    auto find_impl = [this](const program_node* node, const kernel_impl_params& params, shape_types shape_type,
                            const kernel_impl_params* create_params = nullptr) -> std::unique_ptr<primitive_impl> {
        OPENVINO_ASSERT(node != nullptr);
        for (auto& impl_manager : m_available_impls) {
            if ((impl_manager->get_shape_type() & shape_type) != shape_type) {
                continue;
            }

            if (!impl_manager->support_shapes(params)) {
                continue;
            }

            auto impl = impl_manager->create(*node, create_params ? *create_params : params);
            if (impl) {
                return impl;
            }
        }

        return nullptr;
    };

    const auto* const node = &inst.get_node();
    auto& prog = *inst.get_network().get_program();
    auto& kernels_cache = prog.get_kernels_cache();

    // Static impl lookup/compilation params: fake-aligned if available, weights with the original layout, no dynamic pad masks
    auto get_updated_params = [&inst, &params]() {
        // Update param if fake_alignment is available
        auto updated_params = inst.get_fake_aligned_params_if_possible(inst.get_node(), params);
        // Change weights layout of `updated_params` to original one to have valid information
        // in _impl->_weights_reorder_params about required weights format after impl selection
        if (inst.get_node().is_type<fully_connected>() || inst.get_node().is_type<convolution>() || inst.get_node().is_type<deconvolution>()) {
            const auto weights_idx = inst.get_node().get_primitive()->input.size();
            const auto original_weights_memory = inst.dep_memory_ptr(weights_idx);
            updated_params.weights_layout = optional_layout(original_weights_memory->get_layout());
        }

        for (auto& i : updated_params.input_layouts) {
            i.data_padding._dynamic_dims_mask = padding::EMPTY_MASK;
        }
        for (auto& o : updated_params.output_layouts) {
            o.data_padding._dynamic_dims_mask = padding::EMPTY_MASK;
        }
        return updated_params;
    };

    // Only types that were ever added to the static impls cache can hit it; the others (e.g. primitives that run a
    // shape-agnostic impl) skip the lookup, and the params copy too unless an async compilation task needs it.
    const bool lookup_static_impl = prog.has_static_impl_type(node->type());
    const bool compile_async = use_async_compilation && ((inst.get_impl() != nullptr && inst.get_impl()->is_dynamic()) || inst.get_flag(ExecutionFlags::SHAPE_CHANGED));
    const bool has_updated_params = lookup_static_impl || compile_async;
    // Both branches are prvalues, so nothing is copied (kernel_impl_params has no move constructor); the default one is cheap.
    auto updated_params = has_updated_params ? get_updated_params() : kernel_impl_params();

#ifdef ENABLE_ONEDNN_FOR_GPU
    auto ensure_onednn_attrs = [&inst](kernel_impl_params& p) {
        // create() modifies attrs_onednn: only one thread may create impls from it, see the async push below.
        auto attrs_onednn = std::make_shared<dnnl::primitive_attr>();
        std::vector<cldnn::fused_primitive_desc_onednn> fused_desc_onednn;
        inst.get_node().create_onednn_primitive_attributes(p.fused_desc, attrs_onednn, fused_desc_onednn, &p);
        p.attrs_onednn = std::move(attrs_onednn);
        p.fused_desc_onednn = std::move(fused_desc_onednn);
    };
#endif

    // 1. If we have static impl in the cache - use it
    if (lookup_static_impl) {
        auto cached_impl = m_static_impls_cache.get(updated_params);
        if (cached_impl) {
#ifdef ENABLE_ONEDNN_FOR_GPU
            if (cached_impl->is_onednn()) {
                if (!inst._impl_params->fused_desc.empty()) {
                    ensure_onednn_attrs(*inst._impl_params);
                } else {
                    inst._impl_params->fused_desc_onednn.clear();
                }
            }
#endif
            return cached_impl->clone();
        }
    }

#ifdef ENABLE_ONEDNN_FOR_GPU
    if (has(impl_types::onednn)) {
        ensure_onednn_attrs(*inst._impl_params);
        if (has_updated_params) {
            updated_params.attrs_onednn = inst._impl_params->attrs_onednn;
            updated_params.fused_desc_onednn = inst._impl_params->fused_desc_onednn;
        }
    }
#endif

    std::shared_ptr<primitive_impl> dynamic_impl = nullptr;
    // 2. Try to find existing dynamic impl which supports given shapes
    for (auto& impl : m_dynamic_impls_cache) {
        if (impl->m_manager->support_shapes(params)) {
            dynamic_impl = impl;
            break;
        }
    }

    // 3. Try to create new shape agnostic impl & cache it
    // If cached dynamic impls all reject these shapes (e.g. CM for a fused epilogue needing broadcast), the fallback is selected
    // with the runtime params but created from the node's own params, so it stays shape agnostic for other shapes.
    // Without any cached dynamic impl, the node may not support dynamic params at all (e.g. a forced conv kernel): keep using the runtime params.
    if (!dynamic_impl) {
        const auto node_params = m_dynamic_impls_cache.empty() ? nullptr : node->get_kernel_impl_params();
        const kernel_impl_params& create_params = node_params ? *node_params : params;
        dynamic_impl = find_impl(node, params, shape_types::dynamic_shape, node_params.get());
        if (dynamic_impl && !inst.can_be_optimized()) {
            dynamic_impl->set_node_params(*node);
            auto kernels = kernels_cache.compile(create_params, dynamic_impl->get_kernels_source());
            dynamic_impl->set_kernels(std::move(kernels));
            if (!node_params || dynamic_impl->is_dynamic()) {
                m_dynamic_impls_cache.push_back(dynamic_impl);
            }
        }
    }

    // 4. If async compilation is enabled and a dynamic impl serves this shape - compile the static impl asynchronously.
    //    Otherwise step 6 compiles it synchronously, and an async duplicate would run create() concurrently on the same onednn attributes.
    //    A shape-agnostic oneDNN impl would also create() on them in step 3, so revisit this if one is added for an async-eligible type.
    if (compile_async && dynamic_impl) {
        auto& compilation_context = prog.get_compilation_context();
        compilation_context.push_task(updated_params, [&inst, &compilation_context, updated_params, find_impl]() {
            if (compilation_context.is_stopped()) {
                return;
            }
            auto& _program = *inst.get_network().get_program();
            auto& cache = _program.get_implementations_cache();
            {
                // Check existense in the cache one more time as several iterations of model execution could happens and multiple compilation
                // tasks created for same shapes
                if (cache.has(updated_params)) {
                    return;
                }
            }

            std::unique_ptr<primitive_impl> impl = find_impl(&inst.get_node(), updated_params, shape_types::static_shape);

            if (impl && !impl->get_kernels_source().empty()) {
                auto kernels = _program.get_kernels_cache().compile(updated_params, impl->get_kernels_source());
                impl->set_kernels(kernels);
            }
            if (impl) {
                cache.add(updated_params, std::move(impl));
                _program.add_static_impl_type(updated_params.desc->type);
            }
        });
    }

    // 5. If we have any dynamic impl, do adjustment for new shape before returning in back
    if (dynamic_impl) {
        dynamic_impl->update(inst, params);
        return dynamic_impl;
    }

    // 6. Finally, if no impl found so far, we just enforce static impl compilation
    if (!has_updated_params) {
        updated_params = get_updated_params();
    }
    auto static_impl = find_impl(node, updated_params, shape_types::static_shape);
    if (!static_impl) {
        auto stringify_layouts = [](const std::vector<layout>& layouts) {
            if (layouts.empty()) {
                return std::string("<none>");
            }

            std::ostringstream oss;
            oss << layouts[0].to_short_string();
            for (size_t i = 1; i < layouts.size(); ++i) {
                oss << ", " << layouts[i].to_short_string();
            }
            return oss.str();
        };

        std::ostringstream available_impls_oss;
        available_impls_oss << "available_impls: " << m_available_impls.size() << " [";
        for (size_t i = 0; i < m_available_impls.size(); ++i) {
            if (i > 0) {
                available_impls_oss << ",";
            }
            const auto& m = m_available_impls[i];
            available_impls_oss << " {type=" << static_cast<int>(m->get_impl_type()) << ", shape=" << static_cast<int>(m->get_shape_type()) << "}";
        }
        available_impls_oss << " ]";

        OPENVINO_ASSERT(false,
                        "No static impl " + node->id() + ". " + available_impls_oss.str() + ". Input: " + stringify_layouts(updated_params.input_layouts) +
                            ". Output: " + stringify_layouts(updated_params.output_layouts));
    }
    static_impl->set_node_params(*node);
    if (!inst.can_be_optimized()) {
        auto& kernels_cache = prog.get_kernels_cache();
        auto kernels = kernels_cache.compile(updated_params, static_impl->get_kernels_source());
        static_impl->set_kernels(std::move(kernels));
        m_static_impls_cache.add(updated_params, static_impl->clone());
        prog.add_static_impl_type(node->type());
    }

    return static_impl;
}

bool ImplementationsFactory::has(impl_types impl_type) const {
    return std::any_of(m_available_impls.begin(), m_available_impls.end(), [&impl_type](const std::shared_ptr<ImplementationManager>& m) {
        return m->get_impl_type() == impl_type;
    });
}

}  // namespace cldnn

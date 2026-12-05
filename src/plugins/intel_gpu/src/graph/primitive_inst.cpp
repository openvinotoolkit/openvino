// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "alias_analysis.h"
#include "primitive_inst.h"
#include <atomic>

#include <algorithm>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "arg_max_min_inst.h"
#include "assign_inst.h"
#include "border_inst.h"
#include "broadcast_inst.h"
#include "condition_inst.h"
#include "convolution_inst.h"
#include "crop_inst.h"
#include "concatenation_inst.h"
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
#include "paged_attention_inst.h"
#include "permute_inst.h"
#include "pooling_inst.h"
#include "program_helpers.h"
#include "read_value_inst.h"
#include "registry/implementation_manager.hpp"
#include "registry/registry.hpp"
#include "reorder_inst.h"
#include "resample_inst.h"
#include "reshape_inst.h"
#include "scatter_elements_update_inst.h"
#include "scatter_nd_update_inst.h"
#include "scatter_update_inst.h"
#include "shape_of_inst.h"
#include "softmax_inst.h"
#include "stateless_kv_inst.h"
#include "strided_slice_inst.h"
#include "swiglu_inst.h"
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

// UIA-3a-ii: with memory_optimization_mode=unified_pool the "network output" property is judged per output port. In legacy mode (default) the node-level
// flag keeps deciding for every port, exactly as before.
bool unified_pool_mode(const program_node& node) {
    return node.get_program().get_config().get_memory_optimization_mode() == ov::intel_gpu::MemoryOptMode::unified_pool;
}

bool port_is_alloc_output(const program_node& node, size_t port) {
    if (!node.is_output()) {
        return false;
    }
    if (node.get_outputs_count() <= 1 || !unified_pool_mode(node)) {
        return true;
    }
    return node.is_output_port(port);
}

bool is_output_port_buffer(const primitive_inst* prim, size_t port, bool runtime_alloc) {
    const auto& node = prim->get_node();
    if (node.get_outputs_count() <= 1 || !unified_pool_mode(node)) {
        return is_output_buffer(prim, runtime_alloc);
    }
    if (node.is_output_port(port)) {
        return true;
    }
    // optimized-out users of THIS port that end in a network output
    if (runtime_alloc) {
        for (const auto* user : prim->get_user_insts()) {
            const bool reads_port = std::any_of(user->dependencies().begin(), user->dependencies().end(), [&](const auto& dep) {
                return dep.first == prim && static_cast<size_t>(dep.second) == port;
            });
            if (reads_port && is_optimized_output_user<const primitive_inst*>(user)) {
                return true;
            }
        }
    } else {
        for (const auto* user : node.get_users()) {
            const bool reads_port = std::any_of(user->get_dependencies().begin(), user->get_dependencies().end(), [&](const auto& dep) {
                return dep.first == &node && static_cast<size_t>(dep.second) == port;
            });
            if (reads_port && is_optimized_output_user<const program_node*>(user)) {
                return true;
            }
        }
    }
    return false;
}

bool is_user_cpu(const program_node* user) {
    if (user->can_be_optimized()) {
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
    if (user->can_be_optimized()) {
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

bool is_user_lockable_input(const program_node* source, const program_node* user, std::set<const program_node*>& visited) {
    for (auto dep_idx : user->get_lockable_input_ids()) {
        if (dep_idx < user->get_dependencies().size() && !user->is_fused_dep(dep_idx) &&
            user->get_dependencies()[dep_idx].first == source) {
            return true;
        }
    }
    if (user->can_be_optimized() && visited.insert(user).second) {
        for (const auto* next_user : user->get_users()) {
            if (is_user_lockable_input(user, next_user, visited)) {
                return true;
            }
        }
    }
    return false;
}

bool has_any_lockable_input_user(const program_node& node) {
    std::set<const program_node*> visited = {&node};
    for (const auto* user : node.get_users()) {
        if (is_user_lockable_input(&node, user, visited)) {
            return true;
        }
    }
    return false;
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

namespace {
// Test only fault injection (one shot, process wide): the next pass of the armed site of the armed node throws.
std::atomic<size_t> g_fault_id_hash{0};
std::atomic<int> g_fault_site{0};

void inject_fault_if_armed(primitive_inst::fault_site site, const primitive_id& id) {
    if (auto armed = g_fault_id_hash.load(std::memory_order_relaxed)) {
        if (g_fault_site.load(std::memory_order_relaxed) == static_cast<int>(site) && armed == std::hash<std::string>{}(id) &&
            g_fault_id_hash.compare_exchange_strong(armed, 0)) {
            OPENVINO_THROW("[GPU] injected fault of ", id, " at site ", static_cast<int>(site));
        }
    }
}
}  // namespace

void primitive_inst::arm_fault_for_test(const primitive_id& id, fault_site site) {
    g_fault_site.store(static_cast<int>(site));
    g_fault_id_hash.store(id.empty() ? 0 : std::hash<std::string>{}(id));
}

void primitive_inst::arm_prepare_fault_for_test(const primitive_id& id) {
    arm_fault_for_test(id, fault_site::prepare_entry);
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
                                        memory* curr_memory = nullptr,
                                        bool internal_buffer = false,
                                        size_t port_or_index = 0) {
    OPENVINO_ASSERT(!layout.is_dynamic() || layout.has_upper_bound(), "[GPU] Can't allocate output for dynamic layout without upper bound");
    // Use layout with max tensor for dynamic shape with upper bound
    if (_node.get_program().get_config().get_enable_memory_pool()) {
        if (curr_memory != nullptr) {
            pool.release_memory(curr_memory, _node.get_unique_id(), _node.id(), net_id);
            inject_fault_if_armed(primitive_inst::fault_site::pool_get_after_release, _node.id());
        }
        // UIA-4: with unified_active(p) every pool request carries the tensor interval (invalid interval == [0, inf) in the pool); otherwise null.
        pool_request request;
        const pool_request* request_ptr = nullptr;
        if (const auto* sg = _node.get_program().get_storage_graph(); sg != nullptr && sg->unified_active()) {
            request = internal_buffer ? sg->make_internal_request(_node, static_cast<uint16_t>(port_or_index))
                                      : sg->make_output_request(_node, static_cast<uint16_t>(port_or_index));
            request_ptr = &request;
            GPU_DEBUG_IF(!request.interval.valid && reusable_across_network) {
                GPU_DEBUG_LOG << "[UIA-4] pool request of " << _node.id() << (internal_buffer ? " internal buffer " : " output ") << port_or_index
                              << " has an invalid interval ([0, inf), fail closed)" << std::endl;
            }
        }
        return pool.get_memory(layout, _node.id(), _node.get_unique_id(), net_id, memory_dependencies, type, reusable_across_network, reset, _node.is_dynamic(),
                               request_ptr);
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
        _outputs[idx] = mem_new;
        note_output_state(idx, port_mem_state::aliased_borrowed);
        _max_output_layout_count[idx] = mem_new->get_layout().get_linear_size();
        // Refresh dynamic arguments during preparation even if the input shape is unchanged.
        if (is_dynamic()) {
            set_flag(ExecutionFlags::MEMORY_CHANGED);
        }
        // Replacing the primary output means any borrowed remote permute view is no longer active.
        if (idx == 0) {
            _remote_permute_output_alias.reset();
            // F17: an externally bound output is not the reused-dependency alias unless the caller says so afterwards
            _output_aliases_reused_eltw = false;
        }
    }
    return ev;
}

bool primitive_inst::rebind_reused_eltw_output() {
    // Called once from network::allocate_primitives(); later calls are no-ops.
    if (!_reused_eltw_rebind_pending) {
        return true;
    }
    _reused_eltw_rebind_pending = false;
    const void* ctor_ptr = _reused_eltw_ctor_dst_ptr;
    _reused_eltw_ctor_dst_ptr = nullptr;
    const bool deferred = !_outputs.empty() && !_outputs[0] && ctor_ptr == nullptr;  // UIA-1b-ii: the ctor could not bind dst yet
    if (_reused_eltw_dep_idx < 0 || is_dynamic() || is_constant() || _outputs.empty() || (!_outputs[0] && !deferred)) {
        return true;
    }
    // _deps may not be built yet at this point (build_insts_deps() runs after allocate_primitives()); use the node graph.
    if (!_node || static_cast<size_t>(_reused_eltw_dep_idx) >= _node->get_dependencies().size()) {
        return true;
    }
    const auto dep_port = _node->get_dependency_with_port(_reused_eltw_dep_idx);
    const auto dep_inst = _network.get_primitive(dep_port.first->id());
    if (dep_port.second != 0) {
#ifndef NDEBUG
        // F5 downgrades a frozen sum whose addend is not output port 0 (reason 4), so a pending rebind never gets here.
        OPENVINO_ASSERT(false, "[GPU] F5: ", id(), " rebinds an in-place sum dst to output port ", dep_port.second, " of ", dep_port.first->id());
#endif
        GPU_DEBUG_TRACE_DETAIL << id() << ": F19 reused eltw dep " << dep_port.first->id() << " has output port " << dep_port.second
                               << "; keep the constructor binding (F18/P1-M)" << std::endl;
        return false;
    }
    if (!dep_inst || !dep_inst->outputs_allocated() || dep_inst->_outputs.empty() || !dep_inst->_outputs[0]) {
        return false;  // the addend buffer does not exist yet: the rebind was supposed to run but could not
    }
    // Rebind only while dst is still the buffer bound at construction time (compared by raw pointer, no memory::ptr is held).
    if (!deferred && _outputs[0]->buffer_ptr() != ctor_ptr) {
        return false;  // dst was rebound externally: not ours to re-point
    }
    auto& eng = get_network().get_engine();
    auto dep_mem = dep_inst->_outputs[0];
    if (!deferred && eng.is_the_same_buffer(*dep_mem, *_outputs[0])) {
        return true;
    }
    const auto& out_layout = _impl_params->get_output_layout(0);
#ifndef NDEBUG
    OPENVINO_ASSERT(dep_mem->size() >= out_layout.bytes_count(),
                    "F19: dependency buffer of ", dep_inst->id(), " is smaller than the output of ", id());
#endif
    auto new_mem = eng.reinterpret_buffer(*dep_mem, out_layout);
    GPU_DEBUG_TRACE_DETAIL << id() << ": F19 rebind sum dst to output of " << dep_inst->id() << std::endl;
    set_output_memory(new_mem, false, 0);
    _output_aliases_reused_eltw = true;
    return true;
}

#ifdef ENABLE_ONEDNN_FOR_GPU
compiled_post_op_slots get_compiled_post_op_slots(const std::vector<fused_primitive_desc_onednn>& list,
                                                  size_t mem_dep,
                                                  std::initializer_list<onednn_post_op_type> wanted) {
    compiled_post_op_slots res;
    res.kinds.reserve(list.size());
    for (const auto& e : list) {
        post_op_kind kind = post_op_kind::unsupported;
        switch (e.op_type) {
        case onednn_post_op_type::optimized:
        case onednn_post_op_type::scale:
            continue;  // occupies no compiled slot
        case onednn_post_op_type::eltwise_act:
        case onednn_post_op_type::eltwise_clip:
        case onednn_post_op_type::eltwise_linear:
        case onednn_post_op_type::eltwise_round:
        case onednn_post_op_type::eltwise_hardsigmoid:
        case onednn_post_op_type::optimized_eltwise_act:
        case onednn_post_op_type::optimized_eltwise_clip:
        case onednn_post_op_type::optimized_eltwise_linear:
        case onednn_post_op_type::optimized_eltwise_round:
            kind = post_op_kind::eltwise;
            break;
        case onednn_post_op_type::binary_mul:
        case onednn_post_op_type::binary_mul_inplace:
        case onednn_post_op_type::binary_add:
        case onednn_post_op_type::binary_sub:
        case onednn_post_op_type::binary_max:
        case onednn_post_op_type::binary_min:
        case onednn_post_op_type::binary_div:
            kind = post_op_kind::binary;
            break;
        case onednn_post_op_type::binary_relu:
            kind = post_op_kind::prelu;
            break;
        case onednn_post_op_type::sum:
        case onednn_post_op_type::optimized_sum:
            kind = post_op_kind::sum;
            break;
        default:
            break;
        }
        if (!res.slot && e.mem_dep == mem_dep && std::find(wanted.begin(), wanted.end(), e.op_type) != wanted.end()) {
            res.slot = res.kinds.size();
        }
        res.kinds.push_back(kind);
    }
    return res;
}
#endif  // ENABLE_ONEDNN_FOR_GPU

bool primitive_inst::reused_eltw_alias_allowed(int32_t idx) const {
    if (idx < 0 || !_node) {
        return false;
    }
    const fused_primitive_desc* fused_op_desc = nullptr;
    for (const auto& fused_op : _node->get_fused_primitives()) {
        if (fused_op.is_type<eltwise>() && fused_op.deps.size() == 1 && fused_op.has_outer_dep() && fused_op.outer_dep_start_idx == idx) {
            fused_op_desc = &fused_op;
            break;
        }
    }
    if (!fused_op_desc) {
        return false;
    }
    const auto mode = fused_op_desc->typed_desc<eltwise>()->mode;
    if (mode != eltwise_mode::sum && mode != eltwise_mode::prod) {
        return false;
    }
#ifdef ENABLE_ONEDNN_FOR_GPU
    // The impl may be a clone from a cache whose key does not cover the oneDNN post-op structure (F17 C1), and (F5) a sum is only a sum
    // if the impl was actually compiled with one: oneDNN does not bind src1 for a sum, so aliasing dst onto the addend of an impl that
    // was built with a binary_add reads garbage. The answer is therefore taken from the compiled attrs of the actual impl, verified
    // against this node's own post-op list.
    if (!_impl || !_impl->is_onednn()) {
        return false;
    }
    const auto slots = (mode == eltwise_mode::sum)
                           ? get_compiled_post_op_slots(_impl_params->fused_desc_onednn,
                                                        static_cast<size_t>(idx),
                                                        {onednn_post_op_type::sum, onednn_post_op_type::optimized_sum})
                           : get_compiled_post_op_slots(_impl_params->fused_desc_onednn, static_cast<size_t>(idx), {onednn_post_op_type::binary_mul_inplace});
    if (!slots.slot) {
        return false;
    }
    return (mode == eltwise_mode::sum) ? _impl->is_sum_post_op(slots.kinds, *slots.slot)
                                       : _impl->is_binary_mul_inplace_post_op(slots.kinds, *slots.slot);
#else
    return false;
#endif
}

void primitive_inst::bind_output_as_reused_eltw_alias(memory::ptr mem) {
    set_output_memory(std::move(mem), false, 0);
    _output_aliases_reused_eltw = true;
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
    for (size_t i = 0; i < _deps.size(); i++) {
        auto idx = _deps[i].second;
        auto new_shape = _deps[i].first->_impl_params->get_output_layout(idx);
        if (_impl_params->get_input_layout(i) != new_shape) {
            GPU_DEBUG_TRACE_DETAIL << id() << ": update shape dep [" << i << "] : " << _deps[i].first->id()
                                   << " was: " << _impl_params->get_input_layout(i).to_short_string() << " now: " << new_shape.to_short_string() << std::endl;
            _impl_params->input_layouts[i] = new_shape;
            input_shape_changed = true;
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

    // UIA-fix B-1: a previous attempt of this round may have stopped after the layouts were written (the comparison above sees no change then)
    input_shape_changed |= _redo_layouts;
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

        subgraph_input_changed |= _redo_layouts;
        if (!subgraph_input_changed) {
            GPU_DEBUG_TRACE_DETAIL << id() << ": skip shape_update, because it is in shape_of_subgraph and input shape is not changed\n";
            unset_flag(ExecutionFlags::SHAPE_CHANGED);
            return;
        }

        // If the input shape of root ShapeOf node has changed, update node's parameters as well.
        set_flag(ExecutionFlags::SHAPE_CHANGED, subgraph_input_changed);
    }

    // Even though the predecessors' shapes are not changed, the output shape might be updated by the mem_dep
    auto memory_deps = get_node().get_const_memory_deps();
    for (auto& i : get_node().get_shape_infer_dependencies()) {
        if (memory_deps.count(i) > 0) {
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

    if (!get_node().is_type<kv_cache>() && !get_node().is_type<stateless_kv>() && !get_node().is_type<strided_slice>() &&
        !input_shape_changed && _impl_params->get_output_layout().is_static()) {
        if (get_node().is_type<assign>()) {
            // A reset restores the initial layout of the variable even when the assigned shape does not change.
            get_network().get_variable(get_node().as<assign>().get_primitive()->variable_id).set_layout(_impl_params->get_output_layout());
        }
        return;
    }

    std::vector<event::ptr> dependencies_events;
    auto queue_type = get_network().get_stream().get_queue_type();
    bool has_runtime_deps = false;
    bool need_queue_finish = false;
    for (auto& i : get_node().get_shape_infer_dependencies()) {
        // Some primitives may have flexible count of deps (e.g. reshape), thus allow skipping some deps
        if (memory_deps.count(i) > 0 || i >= get_node().get_dependencies().size()) {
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

    _impl_params->memory_deps = memory_deps;

    auto new_layouts = get_node().type()->calc_output_layouts(*_node, *_impl_params);
    for (size_t idx = 0; idx != new_layouts.size(); ++idx) {
        auto& new_layout = new_layouts[idx];
        auto new_pshape = new_layout.get_partial_shape();
        auto& impl_layout = _impl_params->get_output_layout(idx);
        if (get_node().is_type<stateless_kv>() && idx == 1) {
            // stateless_kv updates dedicate padding of output[1] in every iteration, don't accumulate.
        } else if (!get_node().is_type<reshape>() || (!get_node().get_input_layout(0).data_padding.is_dynamic() && !get_node().can_be_optimized())) {
            auto data_padding = padding::max(impl_layout.data_padding, new_layout.data_padding);
            new_layout.data_padding = padding::max(get_node().get_primitive()->get_output_padding(idx), data_padding);
        }

        if (impl_layout != new_layout) {
            GPU_DEBUG_TRACE_DETAIL << id() << ": update shape: was: " << impl_layout.to_short_string() << " now: " << new_layout.to_short_string() << std::endl;
            set_flag(ExecutionFlags::SHAPE_CHANGED);
        }

        _impl_params->output_layouts[idx].data_padding = new_layout.data_padding;
        _impl_params->output_layouts[idx].set_partial_shape(new_pshape);
        _impl_params->output_layouts[idx].data_type = new_layout.data_type;
    }

    // Update descriptors of fused operations and set output_layout's shape to all fused ops
    // It's legal as long as fused ops don't change the shape
    for (auto& fused_prim : _impl_params->fused_desc) {
        for (size_t i = 0; i < fused_prim.output_layouts.size(); ++i) {
            fused_prim.output_layouts[i].set_partial_shape(_impl_params->get_output_layout(i).get_partial_shape());
        }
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
        if (layout.data_type == data_types::f16 && !is_output() && get_node().is_runtime_skippable()) {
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
    _redo_layouts = false;  // update_shape() ran to its end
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
            dep_memory(0).count() < updated_params.input_layouts[0].count()) {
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
    for (const auto& user_inst : get_user_insts()) {
        const auto dependency_idx = user_inst->get_node().get_dependency_index(get_node());

        // Check users of optimized_out inst, as the optimized out inst will not be able to
        // reset it's memory
        if (user_inst->can_be_optimized()) {
            // The optimized out user aliases its data input only. Shape infer dependencies (e.g. the target shape of a reshape)
            // are read on host to calculate the output shape, so they must not be reset. The reset is an asynchronous fill which
            // may overwrite the values that a CPU impl (e.g. shape_of) has already written on host.
            const auto shape_infer_deps = user_inst->get_node().get_shape_infer_dependencies();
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

void primitive_inst::note_output_state(size_t port, port_mem_state state, const primitive_inst* provider, size_t provider_port) {
    ensure_port_state_size();
    if (port >= _output_mem_states.size()) {
        return;
    }
    _output_mem_states[port] = _outputs[port] ? state : port_mem_state::unbound;
    auto& ref = _output_providers[port];
    ref = port_provider_ref{};
    if (state == port_mem_state::aliased_borrowed && provider != nullptr && _outputs[port]) {
        ref.provider = provider;
        ref.provider_port = static_cast<uint16_t>(provider_port);
        if (const auto src = provider->output_memory_ptr(provider_port)) {
            ref.bound_tracker = src->get_mem_tracker().get();
            ref.bound_offset = reinterpret_cast<size_t>(src->buffer_ptr());
        }
    }
}

void primitive_inst::note_allocated_output(size_t port) {
    ensure_port_state_size();
    if (port >= _output_mem_states.size()) {
        return;
    }
    port_mem_state state = port_mem_state::unbound;
    if (_outputs[port]) {
        state = _outputs[port]->from_memory_pool ? port_mem_state::pool_owned : port_mem_state::direct_owned;
    }
    note_output_state(port, state);
}

bool primitive_inst::output_provider_swapped(size_t port) const {
    if (get_output_mem_state(port) != port_mem_state::aliased_borrowed) {
        return false;
    }
    const auto& ref = get_output_provider(port);
    if (ref.provider == nullptr) {
        return false;
    }
    const auto src = ref.provider->output_memory_ptr(ref.provider_port);
    if (!src) {
        return true;  // the provider dropped its buffer: whatever we borrowed is stale
    }
    return src->get_mem_tracker().get() != ref.bound_tracker || reinterpret_cast<size_t>(src->buffer_ptr()) != ref.bound_offset;
}

bool primitive_inst::bind_output_tensor(size_t port, memory::ptr target_mem, const layout& target_layout, port_mem_state new_state,
                                        const primitive_inst* provider, size_t provider_port, bool reinterpret) {
    OPENVINO_ASSERT(target_mem != nullptr, "[GPU] bind_output_tensor: null target for ", id(), " port ", port);
    OPENVINO_ASSERT(port < _outputs.size(), "[GPU] bind_output_tensor: port ", port, " is out of range for ", id());
    OPENVINO_ASSERT(new_state != port_mem_state::unbound && new_state != port_mem_state::pool_owned && new_state != port_mem_state::direct_owned,
                    "[GPU] bind_output_tensor binds borrowed or external memory only, use note_allocated_output() for fresh allocations (", id(), ")");
    ensure_port_state_size();
    auto& engine = get_network().get_engine();
    const auto old_mem = _outputs[port];
    const auto old_state = _output_mem_states[port];
    const bool same_buffer = old_mem && engine.is_the_same_buffer(*old_mem, *target_mem);
    // short circuit: same buffer, same layout, same state (the provider record is refreshed below only when it can differ)
    if (same_buffer && old_mem->get_layout() == target_layout && old_state == new_state && (reinterpret || old_mem.get() == target_mem.get())) {
        note_output_state(port, new_state, provider, provider_port);
        return false;
    }
    // A pool block this port owned is returned before it is replaced (same condition as the legacy per-type code).
    if (old_mem && _mem_allocated && old_state != port_mem_state::aliased_borrowed && old_state != port_mem_state::external_locked &&
        get_node().get_program().get_config().get_enable_memory_pool()) {
        get_network().get_memory_pool().release_memory(old_mem.get(), get_node().get_unique_id(), get_node().id(), get_network_id());
    }
    memory::ptr new_mem = target_mem;
    if (reinterpret) {
        new_mem = engine.reinterpret_buffer(*target_mem, target_layout);
    }
    _outputs[port] = std::move(new_mem);
    note_output_state(port, new_state, provider, provider_port);
    const bool buffer_changed = !same_buffer;
    if (buffer_changed) {
        // direct users must re-read the binding (persistent request, consumed by the first real execution), recordings are stale
        for (auto* user : get_user_insts()) {
            user->set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
        }
        get_network().invalidate_recording();
    }
    return true;
}

void primitive_inst::detach_output_tensor(size_t port) {
    OPENVINO_ASSERT(port < _outputs.size(), "[GPU] detach_output_tensor: port ", port, " is out of range for ", id());
    ensure_port_state_size();
    const auto old_state = _output_mem_states[port];
    if (_outputs[port] && _mem_allocated && old_state != port_mem_state::aliased_borrowed && old_state != port_mem_state::external_locked &&
        get_node().get_program().get_config().get_enable_memory_pool()) {
        get_network().get_memory_pool().release_memory(_outputs[port].get(), get_node().get_unique_id(), get_node().id(), get_network_id());
    }
    _outputs[port] = nullptr;
    if (port < _max_output_layout_count.size()) {
        _max_output_layout_count[port] = 0;
    }
    note_output_state(port, port_mem_state::unbound);
}

void primitive_inst::clear_output_memory() {
    _outputs[0] = nullptr;
    note_output_state(0, port_mem_state::unbound);
    _output_aliases_reused_eltw = false;
    _max_output_layout_count[0] = 0;
    _remote_permute_output_alias.reset();
}

void primitive_inst::release_and_clear_output_memory() {
    // an alias of the reused dependency is not pool memory of this node
    if (_mem_allocated && _outputs[0] && !_output_aliases_reused_eltw) {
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
    if (buffer_descs.size() < _intermediates_memory.size()) {
        // Descriptor count shrank: impls bind every entry of the vector, so the vector must match the descriptors. Large surplus
        // buffers are released; small ones (< output_reclaim_min_size, same policy as dynamic outputs) are parked and reused when the
        // descriptor count grows again, otherwise tiny shared pool blocks lose their last user and are re-created on every switch.
        const size_t reclaim_min_size = get_config().get_output_reclaim_min_size();
        const bool pool_on = get_node().get_program().get_config().get_enable_memory_pool();
        if (_parked_intermediates.size() < _intermediates_memory.size()) {
            _parked_intermediates.resize(_intermediates_memory.size());
        }
        for (size_t i = buffer_descs.size(); i < _intermediates_memory.size(); ++i) {
            if (_intermediates_memory[i] == nullptr) {
                continue;
            }
            if (_intermediates_memory[i]->size() < reclaim_min_size) {
                _parked_intermediates[i] = std::move(_intermediates_memory[i]);
            } else if (pool_on) {
                get_network().get_memory_pool().release_memory(_intermediates_memory[i].get(), get_node().get_unique_id(), id(), get_network_id());
            }
        }
        _intermediates_memory.resize(buffer_descs.size());
        _max_intermediates_memory_sizes.resize(buffer_descs.size());
    }
    if (buffer_descs.empty()) {
        return;
    }

    GPU_DEBUG_CODE(std::string memalloc_info);
    for (size_t i = 0; i < buffer_descs.size(); ++i) {
        if (i == _intermediates_memory.size() && i < _parked_intermediates.size() && _parked_intermediates[i] != nullptr) {
            // Unpark: the normal reuse / reallocate logic below then treats it as an existing slot.
            _max_intermediates_memory_sizes.push_back(_parked_intermediates[i]->size());
            _intermediates_memory.push_back(std::move(_parked_intermediates[i]));
        }
        auto need_lockable = buffer_descs[i].m_lockable;
        const bool is_zero_desc = buffer_descs[i].m_layout.bytes_count() == 0;
        auto alloc_type = (i < _intermediates_memory.size() && _intermediates_memory[i] != nullptr)
                              ? _intermediates_memory[i]->get_allocation_type()
                              : allocation_type::unknown;
        bool can_reuse = (i < _intermediates_memory.size() && _intermediates_memory[i] != nullptr &&
                          i < _max_intermediates_memory_sizes.size() && alloc_type != allocation_type::unknown);
        if (can_reuse) {
            if (is_zero_desc) {
                can_reuse = (_max_intermediates_memory_sizes[i] == 1 && !_intermediates_memory[i]->from_memory_pool);
            } else {
                can_reuse = (buffer_descs[i].m_layout.bytes_count() <= _max_intermediates_memory_sizes[i]);
            }
            can_reuse = can_reuse &&
                        ((need_lockable && alloc_type != cldnn::allocation_type::usm_device) ||
                         (!need_lockable && alloc_type != cldnn::allocation_type::usm_host));
        }

        if (can_reuse) {
            if (!is_zero_desc) {
                _intermediates_memory[i] = get_network().get_engine().reinterpret_buffer(*_intermediates_memory[i], buffer_descs[i].m_layout);
            }
            GPU_DEBUG_CODE(memalloc_info += ((_intermediates_memory.size() > 1) ? ("i" + to_string(i) + ":") : "") + "reuse_buffer");
        } else {
            // TODO: If there is a kernel which requires reset internal buffer in the future,
            // we'll need additional handle for that purpose like need_reset_output_memory
            const bool need_reset = false;
            const bool shareable = !need_lockable && buffer_descs[i].m_shareable;
            if (i < _intermediates_memory.size()) {
                try {
                    _intermediates_memory[i] = allocate_internal_buffer(buffer_descs[i].m_layout, i, need_reset, need_lockable, shareable);
                } catch (...) {
                    // UIA-fix B-1: the old block may already be released to the pool when the new request fails; do not keep a buffer the pool no longer
                    // knows (the retry sees an empty slot and allocates)
                    _intermediates_memory[i] = nullptr;
                    _max_intermediates_memory_sizes[i] = 0;
                    throw;
                }
                _max_intermediates_memory_sizes[i] = _intermediates_memory[i]->size();
            } else {
                // i-th layout has not been allocated yet
                _intermediates_memory.push_back(allocate_internal_buffer(buffer_descs[i].m_layout, i, need_reset, need_lockable, shareable));
                _max_intermediates_memory_sizes.push_back(_intermediates_memory[i]->size());
            }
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
        if (memory_changed && _mem_allocated && _outputs[0] && !_remote_permute_output_alias &&
            get_node().get_program().get_config().get_enable_memory_pool()) {
            get_network().get_memory_pool().release_memory(_outputs[0].get(),
                                                           get_node().get_unique_id(),
                                                           get_node().id(),
                                                           get_network_id());
        }
        _outputs[0] = get_network().get_engine().reinterpret_buffer(*remote_memory, actual_layout);
        note_output_state(0, port_mem_state::aliased_borrowed, permute_inst, 0);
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
            note_output_state(0, port_mem_state::unbound);
        }
    } else {
        _outputs[0] = {};
        note_output_state(0, port_mem_state::unbound);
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
            note_allocated_output(0);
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
        note_output_state(0, port_mem_state::aliased_borrowed);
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
            note_output_state(1, port_mem_state::unbound);
            _max_output_layout_count[1] = 0;
        }
    } else {
        _outputs[1] = nullptr;
        note_output_state(1, port_mem_state::unbound);
    }
    // _outputs[1] exists means it's reused
    if (!is_overflow) {
        GPU_DEBUG_TRACE_DETAIL << id() << ": use present output as SDPA output for non-overflow update" << std::endl;
        _outputs[1] = engine.reinterpret_buffer(*_outputs[0], target_layout);
        note_output_state(1, port_mem_state::aliased_borrowed);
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
                                          is_output_port_buffer(this, 1, true),
                                          nullptr,
                                          true);
            note_allocated_output(1);
            _max_output_layout_count[1] = target_layout.get_linear_size();
            set_flag(ExecutionFlags::MEMORY_CHANGED);
        }
    }
}

void primitive_inst::realloc_outputs(bool prev_execution_skipped) {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("realloc_outputs: " + id()));
    GPU_DEBUG_PROFILED_STAGE(instrumentation::pipeline_stage::memory_allocation);

    const auto& users = get_user_insts();
    if (users.size() == 1 && users.front()->get_node().is_type<concatenation>() && users.front()->get_node().is_runtime_skippable()) {
        auto* concat_inst = users.front();
        if (concat_inst->can_be_optimized()) {
            if (!concat_inst->_allocation_done_by_other) {
                concat_inst->realloc_if_needed();
                concat_inst->_allocation_done_by_other = true;
            }
            this->_outputs[0] = concat_inst->_outputs[0];
            note_output_state(0, port_mem_state::aliased_borrowed, concat_inst, 0);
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

    // UIA-3a-ii: the user-based probes below act on one output port at a time. A port that was bound to an external buffer is skipped by the allocation
    // loop; when every port is bound the function returns as before (single-output nodes keep the exact previous flow).
    std::vector<bool> port_bound(actual_layouts.size(), false);
    const auto users_of_port = [&](size_t port) {
        if (get_node().get_outputs_count() <= 1) {
            return users;
        }
        std::vector<primitive_inst*> port_users;
        for (auto* user : users) {
            for (const auto& dep : user->dependencies()) {
                if (dep.first == this && static_cast<size_t>(dep.second) == port) {
                    port_users.push_back(user);
                    break;
                }
            }
        }
        return port_users;
    };
    const auto all_ports_bound = [&]() {
        return std::all_of(port_bound.begin(), port_bound.end(), [](bool b) {
            return b;
        });
    };

    // stateless_kv picks both outputs from its Result in realloc_outputs_for_stateless_kv().
    if (!get_node().is_type<stateless_kv>()) {
        for (size_t port = 0; port < actual_layouts.size() && port < _outputs.size(); ++port) {
            const auto port_users = users_of_port(port);
            if (port_users.size() != 1 || !port_users.front()->get_node().is_type<reorder>() || !port_users.front()->can_be_optimized()) {
                continue;
            }
            auto* reorder_inst = port_users.front();
            if (reorder_inst->is_output() && reorder_inst->output_memory_ptr() && get_network().has_output_remote_memory_ptr(reorder_inst->id()) &&
                get_network().get_engine().is_the_same_buffer(get_network().get_output_remote_memory(reorder_inst->id()), reorder_inst->output_memory())) {
                if (actual_layouts[port].get_linear_size() <= reorder_inst->get_max_output_layout_count()) {
                    this->_outputs[port] = reorder_inst->_outputs[0];
                    note_output_state(port, port_mem_state::aliased_borrowed, reorder_inst, 0);
                    port_bound[port] = true;
                    GPU_DEBUG_TRACE_DETAIL << id() << ": use reorder user's remote tensor memory for port " << port << " " << this->_outputs[port]->buffer_ptr()
                                           << std::endl;
                    continue;
                }
                GPU_DEBUG_TRACE_DETAIL << reorder_inst->id() << " cannot be optimized for the mismatch between input layout and output layout" << std::endl;
                reorder_inst->set_can_be_optimized(false);
            }
        }
        if (all_ports_bound()) {
            return;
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
    // UIA-3a-ii: probed for every output port (first hop = the users of that port); the ext_block is looked up by (instance, port).
    for (size_t port = 0; port < actual_layouts.size() && port < _outputs.size(); ++port) {
        if (port_bound[port]) {
            continue;
        }
        auto hop = users_of_port(port);
        while (hop.size() == 1 && hop.front()->can_be_optimized()) {
            auto* next = hop.front();
            if (next->get_node().is_output_port(0) || (next->get_node().get_outputs_count() == 1 && next->is_output())) {
                auto* ext_block = get_network().get_output_memory_block(*next, 0);
                if (ext_block) {
                    ext_block->resize(actual_layouts[port]);
                    // P1-L2: the previous output of this node may be its own pool block; drop the stale pool user record
                    // before the buffer is replaced (no-op if the node is not a pool user of it).
                    if (_mem_allocated && _outputs[port] != nullptr && get_node().get_program().get_config().get_enable_memory_pool()) {
                        get_network().get_memory_pool().release_memory(_outputs[port].get(), get_node().get_unique_id(), id(), get_network_id());
                    }
                    _outputs[port] = get_network().get_engine().reinterpret_buffer(*ext_block->memory(), actual_layouts[port]);
                    note_output_state(port, port_mem_state::aliased_borrowed);
                    port_bound[port] = true;
                    _max_output_layout_count[port] =
                        _outputs[port]->get_mem_tracker()->size() / cldnn::data_type_traits::size_of(actual_layouts[port].data_type);
                    GPU_DEBUG_TRACE_DETAIL << id() << ": use ext output memory block via forward probe -> " << next->id() << " - "
                                           << actual_layouts[port].get_linear_size() << "/" << _max_output_layout_count[port] << std::endl;
                    GPU_DEBUG_PROFILED_STAGE_MEMALLOC_INFO("ext_output_block_via_forward_probe");
                }
                break;  // an output node ends the probe (bound, or without an ext_block)
            }
            // Stop at runtime-skippable nodes: their can_be_optimized() is
            // tentative and may flip to false once their prepare_primitive runs.
            if (next->get_node().is_runtime_skippable()) {
                break;
            }
            // views of multi-output nodes are followed on port 0 only
            if (next->get_node().get_outputs_count() > 1) {
                break;
            }
            hop = next->get_user_insts();
        }
    }
    if (all_ports_bound()) {
        _mem_allocated = false;
        return;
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
                note_output_state(0, port_mem_state::aliased_borrowed);

                if (auto* compressed_cache_variable = dynamic_cast<ov::intel_gpu::VariableStateIndirectKVCacheCompressed*>(&variable)) {
                    _outputs[2] = compressed_cache_variable->get_compression_scale_state()->get_memory();
                    note_output_state(2, port_mem_state::aliased_borrowed);

                    if (compressed_cache_variable->has_zp_state()) {
                        _outputs[3] = compressed_cache_variable->get_compression_zp_state()->get_memory();
                        note_output_state(3, port_mem_state::aliased_borrowed);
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
                    note_output_state(j, port_mem_state::unbound);
                    _max_output_layout_count[j] = 0;
                }
            } else {
                GPU_DEBUG_TRACE_DETAIL << id() << " : realloc_if_needed: can_be_optimized = false and memories are not being shared" << std::endl;
                if (!get_network().is_reuse_variable_mem()) {
                    GPU_DEBUG_TRACE_DETAIL << "Update output mem with new variable mem" << std::endl;
                    _outputs[0] = variable.get_memory();
                    note_output_state(0, port_mem_state::aliased_borrowed);
                    _max_output_layout_count[0] = variable.get_actual_mem_size() / dt_sizes_in_B[0];

                    if (auto* compressed_cache_variable = dynamic_cast<ov::intel_gpu::VariableStateIndirectKVCacheCompressed*>(&variable)) {
                        _outputs[2] = compressed_cache_variable->get_compression_scale_state()->get_memory();
                        note_output_state(2, port_mem_state::aliased_borrowed);

                        if (compressed_cache_variable->has_zp_state()) {
                            _outputs[3] = compressed_cache_variable->get_compression_zp_state()->get_memory();
                            note_output_state(3, port_mem_state::aliased_borrowed);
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
                auto fc_impl_params = *user->_impl_params;
                auto fc_input_layout = user->get_node().type()->get_fake_aligned_params(fc_impl_params).input_layouts[0];
                if (fc_input_layout.bytes_count() > updated_layouts[dep_idx].bytes_count()) {
                    GPU_DEBUG_TRACE_DETAIL << id() << ": increase output layout allocation size from " << actual_layouts[dep_idx].to_short_string() << " -> "
                                           << fc_input_layout.to_short_string() << " to meet the input buffer alignment requirements for FC\n";
                    updated_layouts[dep_idx] = fc_input_layout;
                }

                // dynamic quantization is only applied to activation of FC
                if (get_node().is_type<dynamic_quantize>()) {
                    const auto& desc = get_node().as<dynamic_quantize>().get_primitive();
                    auto dyn_quan_layouts = dynamic_quantize_inst::__calc_output_layouts<ov::PartialShape>(get_node().as<dynamic_quantize>(),
                                                                                                            updated_layouts[dep_idx],
                                                                                                            desc->attrs);
                    // Scale, zero-point and precomputed-reduction outputs are read with the fake-aligned row count.
                    for (size_t i = 1; i < dyn_quan_layouts.size() && i < updated_layouts.size(); ++i) {
                        GPU_DEBUG_TRACE_DETAIL << "update layout of dynamic quantize output[" << i << "] "
                                               << dyn_quan_layouts[i].to_short_string() << std::endl;
                        updated_layouts[i] = dyn_quan_layouts[i];
                        updated_output_layouts[i] = dyn_quan_layouts[i];
                    }
                }
            }
        }
    }

    // Clear out memory if was previously reused, but now primitive can't be optimized
    if (!get_node().is_type<concatenation>() && (get_node().is_runtime_skippable() || get_node().is_type<crop>() || get_node().is_type<lora>())) {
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
            // UIA-1b (I-U8 (h)): the same holds when the port borrows from a provider that has swapped its block since the binding, even if
            // this inst executed in the previous round (an executing alias writer such as lora with an empty adapter): the borrowed block
            // may already belong to another node.
            if (prev_execution_skipped || output_provider_swapped(0)) {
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
    // Small buffers are kept: when the shape alternates (e.g. LLM prefill <-> decode), reallocating them on every switch
    // costs more host time than the memory it frees.
    const size_t reclaim_min_size = get_config().get_output_reclaim_min_size();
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
        const bool small_buffer = !get_node().is_type<kv_cache>() && max_output_bytes < reclaim_min_size;  // UIA-4: strictly smaller (a buffer of exactly reclaim_min_size was kept forever)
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
    // F17: the alias is only legal while the ACTUAL impl is a oneDNN impl compiled with binary_mul_inplace for that post-op (an impl
    // cloned from the static impls cache may have been compiled for a node that rejected the in-place mul).
    int32_t reused_eltwmem_idx = -1;
    if (actual_layouts.size() == 1 && _impl && _impl->is_onednn()) {
        reused_eltwmem_idx = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(get_node());
        if (reused_eltwmem_idx != -1 && !reused_eltw_alias_allowed(reused_eltwmem_idx)) {
            reused_eltwmem_idx = -1;
        }
    }
    bool bound_to_reused_eltw = false;
    if (reused_eltwmem_idx != -1) {
        const auto& eltw_inst = get_network().get_primitive(get_node().get_dependency(reused_eltwmem_idx).id());
        auto eltw_mem = eltw_inst->output_memory_ptr();
        if (eltw_mem && eltw_mem->get_mem_tracker() &&
            eltw_mem->get_mem_tracker()->size() >= updated_layouts[0].get_linear_size() * dt_sizes_in_B[0]) {
            // An earlier alias is not pool memory: nothing to release for it.
            if (_mem_allocated && _outputs[0] && !_output_aliases_reused_eltw) {
                get_network().get_memory_pool().release_memory(_outputs[0].get(), get_node().get_unique_id(), id(), get_network_id());
            }
            auto alias_mem = eltw_mem->get_engine()->reinterpret_buffer(*eltw_mem, updated_layouts[0]);
            // pool block -> alias (or a re-pointed alias) is a buffer change the executor must see (args update)
            if (!_outputs[0] || !get_network().get_engine().is_the_same_buffer(*alias_mem, *_outputs[0])) {
                set_flag(ExecutionFlags::MEMORY_CHANGED);
            }
            _outputs[0] = std::move(alias_mem);
            note_output_state(0, port_mem_state::aliased_borrowed, eltw_inst.get(), 0);
            _max_output_layout_count[0] = eltw_mem->get_mem_tracker()->size() / dt_sizes_in_B[0];
            _output_aliases_reused_eltw = true;
            _mem_allocated = false;
            bound_to_reused_eltw = true;
            return;
        }
    }
    if (!bound_to_reused_eltw && _output_aliases_reused_eltw) {
        // dst aliased the dependency buffer in an earlier round but must not now (impl changed, alias rejected, dependency too small):
        // drop the stale alias so the allocation below hands out a private buffer. Tracked by an explicit flag because the dependency
        // may have been re-allocated, which makes a buffer comparison unreliable.
        GPU_DEBUG_TRACE_DETAIL << id() << ": F17 drop stale alias of the reused eltwise dependency" << std::endl;
        clear_output_memory();
    }

    // allocate_output() params of the nodes that don't use fake_aligned_params, built on the first allocation
    std::optional<kernel_impl_params> alloc_params;
    for (size_t i = 0; i < actual_layouts.size(); ++i) {
        if (port_bound[i]) {
            continue;  // UIA-3a-ii: bound to an external buffer by the probes above
        }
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
        // UIA-3a-ii (MO-f): only the port that serves a network endpoint uses the block registered for that endpoint
        if (get_node().is_output_port(i) || (get_node().get_outputs_count() == 1 && is_output())) {
            auto* ext_block = get_network().get_output_memory_block(*this, i);
            if (ext_block) {
                ext_block->resize(updated_output_layouts[i]);
                _outputs[i] = get_network().get_engine().reinterpret_buffer(*ext_block->memory(), actual_layouts[i]);
                note_output_state(i, port_mem_state::aliased_borrowed);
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
            try {
                _outputs[i] = allocate_output(get_network().get_engine(),
                                              get_network().get_memory_pool(),
                                              *_node,
                                              output_alloc_params,
                                              _runtime_memory_dependencies,
                                              get_network_id(),
                                              get_network().is_internal(),
                                              i,
                                              false /* reset */,
                                              is_output_port_buffer(this, i, true),
                                              output_memory_ptr(i).get(),
                                              true);
            } catch (...) {
                // UIA-fix B-1: the old block may already be released to the pool when the new request fails; do not keep a buffer the pool no
                // longer knows (the retry sees an empty port and allocates)
                _outputs[i] = nullptr;
                note_output_state(i, port_mem_state::unbound);
                _max_output_layout_count[i] = 0;
                throw;
            }
            note_allocated_output(i);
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
                _kv_inplace_this_round = true;
                sync_impl_params_cbo();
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
}

bool primitive_inst::is_dynamic_pool_class_holder() const {
    // cheap flags first: is_dynamic() walks the dependencies
    return _node != nullptr && _node->is_pool_class_root() && _node->can_share_buffer() && !_node->is_output() && _node->is_type<concatenation>() &&
           _node->is_dynamic();
}

void primitive_inst::rebind_concat_slots(const memory::ptr& old_block) {
    auto& eng = get_network().get_engine();
    const memory::ptr cur = _outputs.empty() ? nullptr : _outputs[0];
    const bool changed = old_block && (!cur || !eng.is_the_same_buffer(*old_block, *cur));
    const bool fused = can_be_optimized();
    for (auto& d : _deps) {
        primitive_inst* p = d.first;
        if (p == nullptr || p->_outputs.empty()) {
            continue;
        }
        memory::ptr& po = p->_outputs[0];
        if (fused) {
            // every predecessor, SKIP ones and those not yet prepared in this round included; same binding as the concat path of realloc_outputs()
            if (cur && (!po || !eng.is_the_same_buffer(*po, *cur))) {
                // A4 (all builds): the holder block must not change after a non-SKIP predecessor was enqueued in this round: its data would stay in
                // the old block. Unreachable by construction (F9 puts the predecessors right before the concat, the first non-SKIP predecessor's
                // realloc_outputs triggers the holder allocation before its own enqueue); a violation is reported instead of silently re-pointing.
                // (also when the holder block did not change: a late re-point of an enqueued predecessor means its data is in another buffer)
                OPENVINO_ASSERT(p->get_flag(ExecutionFlags::SKIP) || !p->_enqueued_this_round,
                                "[GPU] P1-B-D A4: holder ", id(), " re-points predecessor ", p->id(), " after it was enqueued in this round (holder block changed: ", changed, ")");
                po = cur;
                p->set_flag(ExecutionFlags::MEMORY_CHANGED);
            }
        } else if (changed && cur && po && eng.is_the_same_buffer(*po, *old_block)) {
            const bool skip_pred = !p->_impl_params->get_output_layout().is_static() || p->_impl_params->get_output_layout().count() == 0;
            // A3(b) (all builds): only an empty (SKIP) predecessor may still alias the replaced block. A non-empty one was cleared by the decision point of
            // do_runtime_in_place_concat (B1) before it could be enqueued; clearing it here would be too late (its data is in the old block), so report.
            OPENVINO_ASSERT(skip_pred, "[GPU] P1-B-D A3(b): non-empty predecessor ", p->id(), " of non-fused holder ", id(), " still aliases the replaced holder block");
            // A3(a): re-point to the holder's CURRENT block with count 0: no untracked orphan of old_block, never reused as an own buffer
            po = cur;
            p->_max_output_layout_count[0] = 0;
            p->set_flag(ExecutionFlags::MEMORY_CHANGED);
        }
    }
#ifndef NDEBUG
    // I-B5D
    for (auto& d : _deps) {
        primitive_inst* p = d.first;
        if (p == nullptr || p->_outputs.empty() || !p->_outputs[0] || !cur) {
            continue;
        }
        if (fused) {
            if (p->_impl_params->get_output_layout().is_static() && p->_impl_params->get_output_layout().count() > 0) {
                OPENVINO_ASSERT(eng.is_the_same_buffer(*p->_outputs[0], *cur), "[GPU] P1-B-D I-B5D: fused holder ", id(), " predecessor ", p->id(),
                                " is not bound to the holder block");
            }
        } else {
            // I-B5D'(b): in a non-fused round no non-empty predecessor shares a buffer with the holder's current block (after the decision point)
            const auto& pl = p->_impl_params->get_output_layout();
            if (pl.is_static() && pl.count() > 0) {
                OPENVINO_ASSERT(!eng.is_the_same_buffer(*p->_outputs[0], *cur), "[GPU] P1-B-D I-B5D'(b): non-empty predecessor ", p->id(),
                                " shares the block of the non-fused holder ", id());
            }
        }
        if (!fused && changed) {
            OPENVINO_ASSERT(!(eng.is_the_same_buffer(*p->_outputs[0], *old_block) && p->_max_output_layout_count[0] > 0), "[GPU] P1-B-D I-B5D: predecessor ",
                            p->id(), " of holder ", id(), " keeps the replaced holder block with a non-zero count");
        }
    }
#endif
}

void primitive_inst::realloc_if_needed(bool prev_execution_skipped) {
    const bool dyn_holder = is_dynamic_pool_class_holder();
    memory::ptr old_block = (dyn_holder && !_outputs.empty()) ? _outputs[0] : nullptr;
    realloc_outputs(prev_execution_skipped);
    if (dyn_holder) {
        rebind_concat_slots(old_block);
    }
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

    // Some shape-agnostic kernels are much slower than the static kernels of the same primitive (e.g. resample_ref and
    // resample_opt for blocked layouts, or the reference and the blocked depthwise deconvolution), so repeated shapes
    // get a static impl compiled in the background. Border, concatenation and permute have had shape-agnostic kernels
    // for planar layouts before, so only their b_fs_yx_fsv16 ones do this.
    const auto* selected_impl = node.get_selected_impl();
    const auto is_fsv16 = [](const layout& l) {
        return l.format == format::b_fs_yx_fsv16;
    };
    const bool compile_static_impls = selected_impl != nullptr && selected_impl->is_dynamic() &&
                                      (node.is_type<resample>() || node.is_type<deconvolution>() ||
                                       ((node.is_type<border>() || node.is_type<concatenation>() || node.is_type<permute>()) &&
                                        (is_fsv16(node.get_input_layout(0)) || is_fsv16(node.get_output_layout()))));

    return (compile_conv_impls || compile_fc_impls || compile_gemm_impls || compile_concat_impls || compile_static_impls ||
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

void primitive_inst::set_shape_info_memory(memory::ptr addr) {
    _shape_info_memory = addr;
}

void primitive_inst::allocate_shape_info_memory() {
    int64_t shape_elements = get_node().get_total_shape_info_size();
    _shape_info_memory = get_network().get_engine().allocate_memory(layout{{shape_elements}, data_types::i32, format::bfyx}, false);
}

void primitive_inst::update_shape_info_tensor(const kernel_impl_params& params) {
    if (!_shape_info_memory) {
        allocate_shape_info_memory();
    }

    mem_lock<int32_t> lock(_shape_info_memory, get_network().get_stream());
    auto* shape_info_ptr = lock.data();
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
}

void primitive_inst::update_impl(bool use_async_compilation) {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("update_impl: " + id()));
    GPU_DEBUG_PROFILED_STAGE(instrumentation::pipeline_stage::update_implementation);
    auto prev_impl_str = _impl != nullptr ? _impl->get_kernel_name() : "nullptr";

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

    if (!get_node().is_type<data>() && (!get_node().is_type<mutable_data>() || !get_node().get_dependencies().empty())) {
#ifdef ENABLE_ONEDNN_FOR_GPU
        if (_impls_factory->has(impl_types::onednn)) {
            // create() modifies attrs_onednn: only one thread may create impls from it, see the async push in get_primitive_impl_for_params.
            auto attrs_onednn = std::make_shared<dnnl::primitive_attr>();
            std::vector<cldnn::fused_primitive_desc_onednn> fused_desc_onednn;
            get_node().create_onednn_primitive_attributes(_impl_params->fused_desc, attrs_onednn, fused_desc_onednn, _impl_params.get());
            _impl_params->attrs_onednn = attrs_onednn;
            {
                auto& fused_prims_onednn = _impl_params->fused_desc_onednn;
                fused_prims_onednn.erase(fused_prims_onednn.begin(), fused_prims_onednn.end());
                fused_prims_onednn.insert(fused_prims_onednn.end(), fused_desc_onednn.begin(), fused_desc_onednn.end());
            }
        }
#endif

        inject_fault_if_armed(fault_site::in_update_impl_after_attrs, id());
        _impl = _impls_factory->get_primitive_impl_for_params(*this, *_impl_params, use_async_compilation);
        GPU_DEBUG_TRACE_DETAIL << id() << " impl update: was: " << prev_impl_str << " now: " << _impl->get_kernel_name() << std::endl;
    }

    set_flag(ExecutionFlags::IMPL_CHANGED);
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
        return;
    }
    // Reset paddings used in the previous iteration for crop before executing do_runtime_in_place_crop
    for (auto* u : get_user_insts()) {
        if (u->get_node().is_type<crop>() && u->_impl_params->output_layouts[0].data_padding.is_dynamic()) {
            if (u->get_node().can_be_optimized()) {
                reset_pad(*u->_impl_params, u->_node);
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
    _kv_inplace_this_round = false;
    sync_impl_params_cbo();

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
        _kv_inplace_this_round = false;
        sync_impl_params_cbo();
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
            _kv_inplace_this_round = true;
            sync_impl_params_cbo();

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
    GPU_DEBUG_TRACE_DETAIL << "[do runtime kv_cache opt] " << id() << " can be optimized: " << _kv_inplace_this_round << std::endl;
}

void primitive_inst::do_runtime_skip_gather() {
    // Check pattern
    if (!get_node().is_type<gather>() || !get_node().is_runtime_skippable() || is_output() || _impl_params->has_fused_primitives() ||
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
    // P1-B-D: per-round enqueue marker (read by the A4 check of rebind_concat_slots). This is the decision point of the round: it runs in the prepare of the
    // FIRST predecessor, before any predecessor of the round is enqueued (later predecessors return at the _update_shape_done_by_other check above), so a
    // stale 'true' left by a round that was aborted by an exception (reset_flags() did not run) cannot make A4 fire for the next round.
    if (concat_inst->is_dynamic_pool_class_holder()) {
        concat_inst->_enqueued_this_round = false;
        for (const auto& d : concat_inst->_deps) {
            if (d.first != nullptr) {
                d.first->_enqueued_this_round = false;
            }
        }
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

    // UIA-1a (P1BD-O1): no early return for an unchanged concat output shape: predecessor lengths may change in opposite directions with the total
    // unchanged, so the slot paddings must be recomputed every round.
    // Reset the allocation flag only when the output shape has changed or the holder has no memory (it is re-acquired this round), to allow buffer
    // reallocation by predecessors or by the concat primitive itself if in-place optimization is not possible. _allocation_done_by_other is
    // cross-round state ("the holder was allocated by a predecessor"), read when the next round decides the predecessors' fill and the concat's realloc
    // (UIA-1 review N-17): resetting it in rounds of an unchanged shape would make every predecessor fill (zero) the shared holder.
    if (concat_inst->get_flag(ExecutionFlags::SHAPE_CHANGED) || concat_inst->_outputs.empty() || !concat_inst->_outputs[0]) {
        concat_inst->_allocation_done_by_other = false;
    }

    if (!concat_in_place_optimization::match(concat_inst->get_node(), *concat_inst->_impl_params, pred_params, true)) {
        concat_inst->set_can_be_optimized(false);
        GPU_DEBUG_TRACE_DETAIL << "[In place concat] " << concat_inst->id() << " cannot be optimized " << std::endl;

        // If the in-place concat optimization is not possible on this iteration, but it is applied
        // previously, we need to reset the paddings of its deps' output layouts to the natural
        // values.

        // P1-B-D (B1): a predecessor of a promoted holder that is non-empty this round and still aliases the holder block (it was fused in an earlier
        // round) must write into its OWN buffer now. Its runtime padding may be unchanged (only the dynamic mask), so nothing else triggers a realloc,
        // and the holder may move to another block later in this round. This runs in the first predecessor's prepare, before any predecessor of the
        // round is enqueued. Empty (SKIP) predecessors are re-pointed by rebind_concat_slots instead (null input memory is not relied on).
        if (concat_inst->is_dynamic_pool_class_holder() && !concat_inst->_outputs.empty() && concat_inst->_outputs[0]) {
            auto& eng = concat_inst->get_network().get_engine();
            for (auto& dep : concat_inst->_deps) {
                primitive_inst* p = dep.first;
                if (p == nullptr || p->_outputs.empty() || !p->_outputs[0]) {
                    continue;
                }
                const auto& pl = p->_impl_params->get_output_layout();
                if (pl.is_static() && pl.count() > 0 && eng.is_the_same_buffer(*p->_outputs[0], *concat_inst->_outputs[0])) {
                    GPU_DEBUG_TRACE_DETAIL << "[In place concat] " << p->id() << " aliases the holder block of the rejected concat: own buffer" << std::endl;
                    OPENVINO_ASSERT(!p->_enqueued_this_round, "[GPU] P1-B-D: predecessor ", p->id(), " of holder ", concat_inst->id(),
                                    " was enqueued before the rejected-concat decision of this round");
                    p->clear_output_memory();
                    p->set_flag(ExecutionFlags::MEMORY_CHANGED);
                }
            }
        }

        bool padding_reverted = false;
        size_t dep_idx = 0;
        for (auto& dep : concat_inst->_deps) {
            if (dep.first->_impl_params->output_layouts[0].data_padding != dep.first->get_node().get_output_layout(0).data_padding) {
                dep.first->set_flag(ExecutionFlags::SHAPE_CHANGED);
                dep.first->_impl_params->output_layouts[0].data_padding = dep.first->get_node().get_output_layout(0).data_padding;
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

    // P1-B-D (mirrored B1): a predecessor of a promoted holder that was last bound to its OWN buffer (a rejected round) and whose layout did not change
    // (the runtime padding is back to the same values, the buffer binding is not part of the layout) gets no flag from the padding update above and would
    // keep writing into its own buffer while the fused holder is read from the holder block. Drop the binding now, before any predecessor of the round is
    // enqueued (first predecessor's prepare): it takes the re-acquire path, realloc_outputs() binds it to the holder and triggers the holder allocation
    // before its own enqueue. Empty (SKIP) predecessors are re-pointed by rebind_concat_slots.
    if (concat_inst->is_dynamic_pool_class_holder()) {
        auto& eng = concat_inst->get_network().get_engine();
        const memory::ptr holder_mem = concat_inst->_outputs.empty() ? nullptr : concat_inst->_outputs[0];
        size_t k = 0;
        for (auto& dep : concat_inst->_deps) {
            primitive_inst* p = dep.first;
            const auto& pl = preds_layouts[k++];
            if (p == nullptr || p->_outputs.empty() || !p->_outputs[0] || !pl.is_static() || pl.count() == 0) {
                continue;
            }
            if (!holder_mem || !eng.is_the_same_buffer(*p->_outputs[0], *holder_mem)) {
                GPU_DEBUG_TRACE_DETAIL << "[In place concat] " << p->id() << " is not bound to the holder block of the accepted concat: re-acquire" << std::endl;
                OPENVINO_ASSERT(!p->_enqueued_this_round, "[GPU] P1-B-D: predecessor ", p->id(), " of holder ", concat_inst->id(),
                                " was enqueued before the accepted-concat decision of this round");
                p->clear_output_memory();
                p->set_flag(ExecutionFlags::MEMORY_CHANGED);
            }
        }
    }

    concat_inst->set_can_be_optimized(true);
    GPU_DEBUG_TRACE_DETAIL << "[In place concat] " << concat_inst->id() << ": can_be_optimized " << std::endl;
}

void primitive_inst::do_runtime_skip_scatter_update() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("do_runtime_skip_scatter_update: " + id()));
    // Check pattern
    if ((!get_node().is_type<scatter_update>() && !get_node().is_type<scatter_elements_update>() && !get_node().is_type<scatter_nd_update>()) ||
        !get_node().is_runtime_skippable() || is_output()) {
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

    for (auto* u : get_user_insts()) {
        if (u->get_node().is_type<crop>()) {
            if (u->get_node().can_be_optimized()) {
                GPU_DEBUG_TRACE_DETAIL << "[In place crop] update shape for " << u->id() << std::endl;
                u->update_shape();
                u->_update_shape_done_by_other = true;

                const auto& crop_users = u->get_user_insts();
                std::pair<const program_node*, layout> user_info;
                primitive_inst* reshape_inst = nullptr;
                if (crop_users.size() == 1 && crop_users.front()->get_node().is_type<reshape>()) {
                    OPENVINO_ASSERT(crop_users.size() == 1, "[GPU] Expected number of reshape users is 1, but it is ", crop_users.size());
                    reshape_inst = crop_users.front();
                    if (!reshape_inst->_update_shape_done_by_other) {
                        GPU_DEBUG_TRACE_DETAIL << "[In place crop] update shape for " << reshape_inst->id() << std::endl;
                        reshape_inst->update_shape();
                        reshape_inst->_update_shape_done_by_other = true;
                    }
                    user_info.first = &reshape_inst->get_node();
                    user_info.second = reshape_inst->_impl_params->get_output_layout();
                }

                layout crop_layout = u->_impl_params->get_output_layout();
                auto pred_layout = _impl_params->get_output_layout();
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
                        auto* reshape_inst = crop_users.front();
                        reshape_inst->_impl_params->output_layouts[0] = user_info.second;
                        reshape_inst->set_flag(ExecutionFlags::SHAPE_CHANGED);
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
                        auto* reshape_inst = crop_users.front();
                        reshape_inst->_impl_params->output_layouts[0] = user_info.second;
                        reshape_inst->set_flag(ExecutionFlags::SHAPE_CHANGED);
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
}

void primitive_inst::do_runtime_skip_lora() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("do_runtime_skip_lora: " + id()));
    if (!get_node().is_type<lora>() || !get_node().is_runtime_skippable() || is_output()) {
        return;
    }

    const size_t lora_inputs_end = std::min(_impl_params->desc->input_size(), _impl_params->input_layouts.size());
    bool is_empty_lora = lora_inputs_end > 2;
    for (size_t i = 2; i < lora_inputs_end; ++i) {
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
    // UIA-1a (I-U11): ARG_UPDATE_REQUIRED is persistent, it is only cleared by execute() after the kernel actually ran (and the node is not optimized out)
    const bool keep_arg_update = _impl_params->flags.test(ExecutionFlags::ARG_UPDATE_REQUIRED);
    _impl_params->flags.reset();
    if (keep_arg_update) {
        _impl_params->flags.set(ExecutionFlags::ARG_UPDATE_REQUIRED);
    }
    _enqueued_this_round = false;
}

void primitive_inst::reset_round_entry_state() {
    // Only the per-round markers. Everything else is deliberately NOT touched: flags (construction time IMPL/SHAPE/MEMORY_CHANGED and the state
    // initializer SKIP must survive until consumed), _round_exec_mode, _kv_inplace_this_round and _allocation_done_by_other (cross-round state).
    _enqueued_this_round = false;
    _update_shape_done_by_other = false;
}

void primitive_inst::reset_after_exception() {
    // Exception path: same effect as the end-of-round reset_flags() plus the shape-update marker. Nothing else is restored (UIA-1 review N-18;
    // _allocation_done_by_other is cross-round state, N-17).
    reset_flags();
    _update_shape_done_by_other = false;
    // UIA-fix B-1: the attempt may have stopped between update_shape() (new layouts already written to _impl_params) and the impl/memory update.
    // A retry with the same shape compares equal and would run the stale impl/buffers: ask for the construction time state (everything changed).
    if (!get_node().is_type<data>()) {
        set_flag(ExecutionFlags::IMPL_CHANGED);
        set_flag(ExecutionFlags::SHAPE_CHANGED);
        set_flag(ExecutionFlags::MEMORY_CHANGED);
        if ((is_dynamic() || get_node().is_in_shape_of_subgraph()) && !has_inner_networks()) {
            _redo_layouts = true;
            _redo_resources = true;
        }
    }
}

static bool has_non_constant_weights(const program_node& node) {
    const bool weightable = node.is_type<fully_connected>() || node.is_type<convolution>() || node.is_type<deconvolution>();
    return weightable && !node.get_dependency(node.get_primitive()->input.size()).is_constant();
}

void primitive_inst::prepare_primitive() {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle(id() + "::prepare"));
    const auto& primitive_id = id();
    inject_fault_if_armed(primitive_inst::fault_site::prepare_entry, primitive_id);
    if (!_has_valid_input) {
        // For unfused network with dynamic_quantization, we may have empty/unused input
        GPU_DEBUG_TRACE_DETAIL << primitive_id << " does not have valid input. do nothing" << std::endl;
        return;
    }
    GPU_DEBUG_TRACE_DETAIL << "-----------------------------------------------------------------" << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "Execute " << id() << " (type: " << _impl_params->desc->type_string() << ") " << std::endl;
    for (size_t i = 0; i < _deps.size(); ++i) {
        GPU_DEBUG_TRACE_DETAIL << "- inputs[" << i << "] : " << _deps[i].first->id() << std::endl;
    }
    GPU_DEBUG_TRACE_DETAIL << "-----------------------------------------------------------------" << std::endl;

    // If it is optimized out or skipped for zero dimension at the previous iteration,
    // Set this flag true to reset output memory in realloc_if_needed.
    const bool prev_execution_skipped = can_be_optimized() || (_impl_params->output_layouts[0].is_static() && _impl_params->output_layouts[0].count() == 0);
    const auto orig_outputs = _outputs;
    const bool output_reallocation_requested = _output_reallocation_requested ||
        (_remote_permute_output_alias && !get_network().is_output_remote_memory(*_remote_permute_output_alias));
    _output_reallocation_requested = false;
    bool outputs_reallocated = false;
    const bool refresh_weights = is_dynamic() && has_non_constant_weights(get_node());
    if ((is_dynamic() || get_node().is_in_shape_of_subgraph()) && !has_inner_networks()) {
        do_runtime_in_place_concat();
        update_shape();
        inject_fault_if_armed(fault_site::after_update_shape, primitive_id);

        if (_impl_params->output_layouts[0].count() == 0) {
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
        do_runtime_skip_resample();

        if (can_be_optimized() && get_node().is_type<permute>() && get_node().is_runtime_skippable() && output_memory_ptr() &&
            get_network().is_output_remote_memory(*output_memory_ptr()) &&
            (!input_memory_ptr() || !get_network().get_engine().is_the_same_buffer(input_memory(), output_memory()))) {
            set_can_be_optimized(false);
            if (prev_execution_skipped) {
                set_flag(ExecutionFlags::SHAPE_CHANGED);
            }
        }

        if (!is_valid_fusion()) {
            OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("unfused_subgraph_build: " + id()));
            get_unfused_subgraph();
            _use_unfused_subgraph = true;
            const bool out_of_order_queue = get_network().get_stream().get_queue_type() == QueueTypes::out_of_order;
            if (out_of_order_queue) {
                for (auto& input : _exec_deps) {
                    add_dep_event(input->get_impl_params()->out_event);
                }
            }
            return;
        }

        if (_use_unfused_subgraph) {
            // The output still points to the unfused subgraph's buffer, so re-select impl and reallocate output.
            _use_unfused_subgraph = false;
            clear_output_memory();
            set_flag(ExecutionFlags::SHAPE_CHANGED);
        }

        // Synchronize non-const / non-input_layout lockable inputs before update_impl / requires_update host mem_locks
        {
            const auto lockable_input_ids = get_node().get_lockable_input_ids();
            if (!lockable_input_ids.empty() && (!_impl || !_impl->is_cpu())) {
                std::vector<event::ptr> lockable_events;
                bool need_stream_finish = false;
                for (auto port : lockable_input_ids) {
                    if (port >= _deps.size() || get_node().is_fused_dep(port)) {
                        continue;
                    }
                    auto* dep_inst = _deps[port].first;
                    auto dep_port = _deps[port].second;
                    if (dep_inst->get_node().is_type<data>() || dep_inst->get_node().is_constant()) {
                        continue;
                    }
                    if (auto dep_mem = dep_inst->output_memory_ptr(dep_port)) {
                        _impl_params->memory_deps[port] = dep_mem;
                    }
                    if (dep_inst->get_node().is_type<input_layout>()) {
                        continue;
                    }
                    const bool dep_is_cpu = dep_inst->get_impl() ? dep_inst->get_impl()->is_cpu()
                                                                 : dep_inst->get_node().get_preferred_impl_type() == impl_types::cpu;
                    if (!dep_is_cpu) {
                        if (auto ev = dep_inst->get_impl_params()->out_event) {
                            lockable_events.push_back(ev);
                        } else {
                            need_stream_finish = true;
                        }
                    }
                }
                if (!lockable_events.empty()) {
                    get_network().get_stream().wait_for_events(lockable_events);
                }
                if (need_stream_finish) {
                    get_network().get_stream().finish();
                }
            }
        }

        // UIA-fix B-1: a previous attempt may have stopped before its impl/memory update was done (see _redo_resources)
        if (_redo_resources) {
            set_flag(ExecutionFlags::SHAPE_CHANGED);
        }
        // Try update impl if current impl is dynamic because opt kernel may be added to impl cache through async compilation.
        // Only try update weight and realloc when impl is updated.
        const bool can_use_async_compilation = use_async_compilation();
        const bool shape_changed = get_flag(ExecutionFlags::SHAPE_CHANGED);
        if (shape_changed || !_impl || (!shape_changed && _impl->is_dynamic() && can_use_async_compilation)) {
            update_impl(can_use_async_compilation);
            if (get_flag(ExecutionFlags::IMPL_CHANGED)) {
                update_weights();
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
        if (get_node().is_type<stateless_kv>() && !get_flag(ExecutionFlags::IMPL_CHANGED)) {
            realloc_if_needed(prev_execution_skipped);
        }

        // Paged Attention may require dispatch data update and internal buffers reallocation
        // even if the input shapes haven't been changed
        if (get_node().is_type<paged_attention>() && !get_flag(ExecutionFlags::IMPL_CHANGED) && _impl->requires_update(*this, *_impl_params)) {
            _impl->update(*this, *_impl_params);
            set_flag(ExecutionFlags::SHAPE_CHANGED);

            realloc_if_needed(prev_execution_skipped);
            outputs_reallocated = true;
        }

        OPENVINO_ASSERT(_impl_params->get_output_layout().is_static(),
                        "[GPU] Can't execute ",
                        primitive_id,
                        " primitive as output layout is dynamic in runtime");
    } else if (!has_inner_networks()) {
        // Static path: populate memory_deps for non-const lockable_input_ids and wait for upstream GPU events
        const auto lockable_input_ids = get_node().get_lockable_input_ids();
        if (!lockable_input_ids.empty() && (!_impl || !_impl->is_cpu())) {
            std::vector<event::ptr> lockable_events;
            bool need_stream_finish = false;
            for (auto port : lockable_input_ids) {
                if (port >= _deps.size() || get_node().is_fused_dep(port)) {
                    continue;
                }
                auto* dep_inst = _deps[port].first;
                auto dep_port = _deps[port].second;
                if (dep_inst->get_node().is_type<data>() || dep_inst->get_node().is_constant()) {
                    continue;
                }
                if (auto dep_mem = dep_inst->output_memory_ptr(dep_port)) {
                    _impl_params->memory_deps[port] = dep_mem;
                }
                if (dep_inst->get_node().is_type<input_layout>()) {
                    continue;
                }
                const bool dep_is_cpu = dep_inst->get_impl() ? dep_inst->get_impl()->is_cpu()
                                                             : dep_inst->get_node().get_preferred_impl_type() == impl_types::cpu;
                if (!dep_is_cpu) {
                    if (auto ev = dep_inst->get_impl_params()->out_event) {
                        lockable_events.push_back(ev);
                    } else {
                        need_stream_finish = true;
                    }
                }
            }
            if (!lockable_events.empty()) {
                get_network().get_stream().wait_for_events(lockable_events);
            }
            if (need_stream_finish) {
                get_network().get_stream().finish();
            }
        }
    }
    _update_shape_done_by_other = false;  // reset
    OPENVINO_ASSERT(_impl != nullptr, "[GPU] Implementation is nullptr for ", primitive_id, " primitive");

    // Re-acquire output memory after an external binding change or a double-buffer flip.
    if (is_dynamic() && !has_inner_networks() && !_outputs.empty() &&
        (std::any_of(_outputs.begin(), _outputs.end(), [](const auto& m) { return m == nullptr; }) || (!outputs_reallocated && output_reallocation_requested))) {
        // UIA-3a-ii: any cleared port (not only port 0) must be re-acquired, e.g. an external buffer bound to port 1 after invalidation of the node
        realloc_if_needed(prev_execution_skipped);
        set_flag(ExecutionFlags::MEMORY_CHANGED);
    }

    std::function<bool(const cldnn::primitive_inst*)> has_dynamic_dependencies_insts =
        [&has_dynamic_dependencies_insts](const cldnn::primitive_inst* prim_inst) {
            return std::any_of(prim_inst->_deps.begin(), prim_inst->_deps.end(), [&has_dynamic_dependencies_insts](const auto& dep) {
                const cldnn::primitive_inst* dep_inst = dep.first;
                if (dep_inst->get_flag(ExecutionFlags::MEMORY_CHANGED)) {
                    return true;
                }
                if (dep_inst->can_be_optimized()) {
                    if (has_dynamic_dependencies_insts(dep_inst)) {
                        return true;
                    }
                }
                return false;
            });
        };

    bool need_args_update = get_flag(ExecutionFlags::IMPL_CHANGED) || get_flag(ExecutionFlags::MEMORY_CHANGED);

    // Output buffer may be changed under the following conditions, so we need to set args to kernel on each iteration
    if (get_flag(ExecutionFlags::ARG_UPDATE_REQUIRED) || (is_dynamic() && (need_args_update || refresh_weights)) || has_mutable_input() || is_output() ||
        has_dynamic_dependencies_insts(this) || _use_shared_kernels) {
        // For ocl_v2 impls we call set args based in flag in the execute() impl, so need to update the flag here
        set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
        set_arguments();
    }
    _redo_resources = false;  // the impl, the memory and the arguments of this round are done
    on_execute();

    if (!get_node().is_type<condition>() && !get_node().is_type<loop>()) {
        for (size_t i = 0; i < _outputs.size(); ++i) {
            if (!orig_outputs[i] && !_outputs[i]) {
                continue;
            }

            if ((!orig_outputs[i] && _outputs[i]) || (orig_outputs[i] && !_outputs[i])) {
                set_flag(ExecutionFlags::MEMORY_CHANGED);
                break;
            }
            if (!get_network().get_engine().is_the_same_buffer(*orig_outputs[i], *_outputs[i])) {
                set_flag(ExecutionFlags::MEMORY_CHANGED);
                break;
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
        auto& strm = get_network().get_stream();
        if (strm.get_queue_type() != QueueTypes::out_of_order && needs_completion_event() && _impl_params->dep_events.empty()) {
            set_out_event(strm.enqueue_marker({}));
        } else {
            set_out_event(strm.aggregate_events(_impl_params->dep_events));
        }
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
        note_output_state(0, port_mem_state::aliased_borrowed);

        _impl_params->output_layouts[0] = _unfused_subgraph->get_output_layout(last_prim_id);
        set_out_event(outputs.at(last_prim_id).get_event());
        return;
    }

    inject_fault_if_armed(fault_site::before_kernel_enqueue, id());
    set_out_event(_impl->execute(_impl_params->dep_events, *this));
    _enqueued_this_round = true;
    // UIA-1a (I-U11): the persistent request is consumed only by an execution that really ran the kernels; an optimized-out round keeps it
    if (!can_be_optimized()) {
        unset_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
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
    }
}

void primitive_inst::configure_shape_of_dependencies() {
    if (_dependant_shape_of_insts.empty()) {
        for (const auto* shape_of : get_node().get_dependant_shape_of_nodes()) {
            _dependant_shape_of_insts.push_back(get_network().get_primitive(shape_of->id()).get());
        }
    }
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
      _round_exec_mode(node.get_exec_mode() == exec_mode::run_kernel ? exec_mode::run_kernel : exec_mode::noop_skip),
      _is_kv_cache_inst(node.is_type<kv_cache>()),
      _can_share_buffer(node.can_share_buffer()),
      _is_constant(node.is_constant()),
      _needs_completion_event(is_any_user_cpu(node.get_users()) || has_any_lockable_input_user(node) || node.is_output() || node.is_shape_infer_dep()) {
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
    // P1-B-S: a predecessor slot of a promoted in-place concat class never owns memory; the holder constructor (concatenation.cpp, build_deps)
    // binds its buffer. Placed here (not in do_allocate_memory) because reorder/permute call the parent constructor directly.
    if (allocate_memory && allocation_route(node, 0, node.can_be_optimized()) == alloc_route::ZERO_ALLOC_MEMBER) {
        allocate_memory = _mem_allocated = false;
    }

    bool ctor_attached_mutable_data = false;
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

        // F17: a prod needs the actual impl to be compiled with binary_mul_inplace (no impl yet means not allowed). Checked before the
        // input_layout pre-allocation below, which must not happen for a rejected alias.
        if (auto reused_eltwmem_idx = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(node);
            reused_eltwmem_idx != -1 && reused_eltw_alias_allowed(reused_eltwmem_idx)) {
            // sum post-op can use the input buffer as the output buffer
            auto& eltw_node = node.get_dependency(reused_eltwmem_idx);
            const auto& eltw_inst = _network.get_primitive(eltw_node.id());
            if (eltw_node.is_type<input_layout>() && !eltw_inst->outputs_allocated()) {
                auto eltw_mem = _network.get_engine().allocate_memory(eltw_node.get_output_layout(),
                                                                      _network.get_engine().get_preferred_memory_allocation_type(),
                                                                      /*reset*/ false);
                eltw_inst->set_output_memory(eltw_mem, /*check*/ false);
            }
            // UIA-1b-ii: an optimized-out static view dependency (reshape) is bound centrally in allocate_primitives() after all instances
            // exist, so it may have no memory yet. The dst then stays unbound here; rebind_reused_eltw_output() (same pass, topological order)
            // binds it to the final owner buffer. Deferred writers keep the flag so the I-F5-3 check below still sees the alias intent.
            const bool deferred_dst = !eltw_inst->outputs_allocated() && !node.is_dynamic() && eltw_node.can_be_optimized();
            memory::ptr new_mem = nullptr;
            if (!deferred_dst) {
                auto& eltw_mem = eltw_inst->output_memory();
                new_mem = eltw_mem.get_engine()->reinterpret_buffer(eltw_mem, node.get_output_layout());
            }
            // F19: a static oneDNN sum or binary_mul_inplace writer writes into the dep buffer; remember it so allocate_primitives()
            // can rebind dst once the dep (possibly an optimized view) has been re-pointed to its final owner.
            if (!node.is_dynamic()) {
                for (const auto& fused_op : node.get_fused_primitives()) {
                    if (fused_op.is_type<eltwise>() && fused_op.deps.size() == 1 && fused_op.has_outer_dep() &&
                        (fused_op.typed_desc<eltwise>()->mode == eltwise_mode::sum ||
                         fused_op.typed_desc<eltwise>()->mode == eltwise_mode::prod) &&
                        fused_op.outer_dep_start_idx == reused_eltwmem_idx) {
                        _reused_eltw_dep_idx = reused_eltwmem_idx;
                        _reused_eltw_ctor_dst_ptr = new_mem ? new_mem->buffer_ptr() : nullptr;
                        _reused_eltw_rebind_pending = true;
                        break;
                    }
                }
            }
            _outputs.push_back(new_mem);
            _output_aliases_reused_eltw = true;
        } else {
            // TODO: Remove WA for arg_max_min node.
            // For now it's required to handle the case when only second output of TopK primitive is used in plugin,
            // but kernels always write both outputs to the same memory object which leads to wrong result.
            if (user_count == 1 && mutable_data_count == 1 && !node.is_type<arg_max_min>() && !node.is_type<experimental_detectron_roi_feature_extractor>()) {
                for (const auto& user : node.get_users()) {
                    if (user->is_type<mutable_data>()) {
                        ctor_attached_mutable_data = true;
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
    // UIA-1b: initial port states. Memory that came from the ctor allocation paths is pool/direct owned; the reused-eltwise alias and the
    // mutable_data attached memory are borrowed.
    _output_mem_states.assign(_outputs.size(), port_mem_state::unbound);
    _output_providers.assign(_outputs.size(), port_provider_ref{});
    for (size_t i = 0; i < _outputs.size(); ++i) {
        if (!_outputs[i]) {
            continue;
        }
        if ((i == 0 && _output_aliases_reused_eltw) || ctor_attached_mutable_data) {
            note_output_state(i, port_mem_state::aliased_borrowed);
        } else {
            note_allocated_output(i);
        }
    }
#ifdef ENABLE_ONEDNN_FOR_GPU
    // F5 I-F5-3 (Release on purpose: a loud failure at network construction beats silently summing onto uninitialized memory). A static
    // node whose impl was compiled with an in-place sum must have its dst bound to the addend: oneDNN does not bind src1 for a sum.
    // Covers nodes that skipped allocation (a slot of an in-place concat) as well: no frozen sum may survive there, F5 downgrades it.
    if (!node.is_dynamic() && _impl && _impl->is_onednn()) {
        for (const auto& e : _impl_params->fused_desc_onednn) {
            if (e.op_type != onednn_post_op_type::sum && e.op_type != onednn_post_op_type::optimized_sum) {
                continue;
            }
            const auto slots = get_compiled_post_op_slots(_impl_params->fused_desc_onednn,
                                                          e.mem_dep,
                                                          {onednn_post_op_type::sum, onednn_post_op_type::optimized_sum});
            OPENVINO_ASSERT(!slots.slot || !_impl->is_sum_post_op(slots.kinds, *slots.slot) || _output_aliases_reused_eltw,
                            "[GPU] F5: the oneDNN impl of ", id(), " was compiled with an in-place sum on dependency ", e.mem_dep,
                            " but the output buffer is not bound to the addend (allocate_memory=", allocate_memory, ")");
        }
    }
#endif  // ENABLE_ONEDNN_FOR_GPU
}

#ifdef GPU_DEBUG_CONFIG
// B0/D0 allocation trace (GPU_DEBUG only, behavior neutral): classifies one allocation and records it in the pool of the network.
// Category priority for off-pool allocations (first match wins), fixed by the orchestrator and checked by alloc_trace_summary_test:
//   1 shape_of, 2 kv_variable, 3 network_output, [internal buffers: internal_buffer], 4 inplace_concat_group, 5 sum_root,
//   6 multi_output_port, 7 constant, 8 other.
alloc_category classify_off_pool_allocation(const program_node& node, bool can_be_optimized, size_t idx, bool is_internal_buffer) {
    if (node.is_in_shape_of_subgraph()) {
        return alloc_category::shape_of;
    }
    if (node.is_type<kv_cache>() || node.is_type<stateless_kv>() || node.is_type<read_value>() || node.is_type<assign>()) {
        return alloc_category::kv_variable;
    }
    if (is_internal_buffer ? node.is_output() : port_is_alloc_output(node, idx)) {
        return alloc_category::network_output;
    }
    if (is_internal_buffer) {
        return alloc_category::internal_buffer;
    }
    if ((node.is_type<concatenation>() && can_be_optimized) || program_helpers::in_place_concat_holder_of(node) != nullptr) {
        return alloc_category::inplace_concat_group;
    }
    const bool constant_like = node.is_type<data>() || node.is_type<input_layout>() || node.is_type<mutable_data>() || node.is_constant();
    if (!node.can_share_buffer() && !constant_like) {
        return alloc_category::sum_root;
    }
    if (idx > 0 && node.get_outputs_count() > 1) {
        return alloc_category::multi_output_port;
    }
    if (constant_like) {
        return alloc_category::constant;
    }
    return alloc_category::other;
}

static void trace_allocation(memory_pool& pool,
                             const program_node& node,
                             bool can_be_optimized,
                             size_t idx,
                             uint64_t bytes,
                             uint32_t net_id,
                             bool pooled,
                             const char* reason,
                             bool is_internal_buffer) {
    alloc_trace_record rec;
    rec.node_id = node.id();
    rec.unique_id = node.get_unique_id();
    rec.port = idx;
    rec.bytes = bytes;
    rec.network_id = net_id;
    rec.pooled = pooled;
    rec.is_internal_buffer = is_internal_buffer;
    rec.is_output_node = node.is_output();
    rec.multi_output_node = node.get_outputs_count() > 1;
    rec.reason = reason;
    if (pooled) {
        rec.category = alloc_category::pooled;
    } else if (!node.get_program().get_config().get_enable_memory_pool()) {
        rec.category = alloc_category::pool_disabled;
    } else {
        rec.category = classify_off_pool_allocation(node, can_be_optimized, idx, is_internal_buffer);
    }
    pool.record_alloc_trace(rec, node.get_program().get_config().get_dump_alloc_trace() > 1);
    GPU_DEBUG_IF(node.get_program().get_config().get_dump_alloc_trace() > 1) {
        GPU_DEBUG_COUT << "[alloc_trace] net=" << net_id << " node=" << rec.node_id << " uid=" << rec.unique_id << (is_internal_buffer ? " ibuf=" : " port=")
                       << idx << " bytes=" << bytes << " pooled=" << pooled << " category=" << to_string(rec.category) << " reason=" << reason << std::endl;
    }
}
#endif  // GPU_DEBUG_CONFIG

memory::ptr primitive_inst::allocate_internal_buffer(const layout& layout, size_t idx, bool reset, bool lockable, bool shareable) {
    const bool has_non_allocated_output = std::any_of(_outputs.begin(), _outputs.end(), [](const auto& output) {
        return output == nullptr;
    });
    if (_impl == nullptr || _outputs.empty() || has_non_allocated_output) {
        return nullptr;
    }

    auto device_mem_acc = [&](size_t a, std::pair<primitive_inst*, int32_t> b) {
        if (!b.first->mem_allocated()) {
            return a;
        }
        auto res = a;
        for (size_t i = 0; i < b.first->outputs_memory_count(); ++i) {
            if (b.first->output_memory(i).get_allocation_type() == allocation_type::usm_device ||
                b.first->output_memory(i).get_allocation_type() == allocation_type::cl_mem) {
                return a + b.first->output_memory().size();
            }
        }
        return res;
    };

    auto& engine = get_network().get_engine();
    bool input_device_mem = false;

    // NOTE: Currently the ocl driver aborts at runtime when there are layers using device memory close to max size within multiple streams.
    // Decided the limitation as 85 % empirically, but still it needs further investigation.
    const auto& inst_deps = get_network().get_primitives(get_node().get_dependencies());

    auto total_device_mem_size = std::accumulate(inst_deps.begin(), inst_deps.end(), size_t(0), device_mem_acc);
    for (const auto& output : _outputs) {
        if (output->get_allocation_type() == allocation_type::usm_device) {
            total_device_mem_size += output->size();
        }
    }

    int64_t available_device_mem_size = engine.get_device_info().max_global_mem_size - total_device_mem_size;
    // TODO: check if this logic is needed
    // check if there is any device mem input
    if (engine.supports_allocation(allocation_type::usm_device)) {
        for (const auto& dep : inst_deps) {
            if (dep.first->output_memory_ptr() && dep.first->output_memory_ptr()->get_allocation_type() == allocation_type::usm_device) {
                input_device_mem = true;
                break;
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

    if (lockable) {
        shareable = false;
    }

    if (layout.bytes_count() == 0) {
        if (_intermediates_memory.size() > idx && _intermediates_memory[idx] != nullptr &&
            get_node().get_program().get_config().get_enable_memory_pool()) {
            get_network().get_memory_pool().release_memory(_intermediates_memory[idx].get(), get_node().get_unique_id(), id(), get_network_id());
        }
        const cldnn::layout placeholder_layout{ov::PartialShape{1}, data_types::u8, format::bfyx};
        auto ret_mem = engine.allocate_memory(placeholder_layout, alloc_type, false);
#ifdef GPU_DEBUG_CONFIG
        GPU_DEBUG_IF(get_config().get_dump_alloc_trace()) {
            trace_allocation(get_network().get_memory_pool(),
                             *_node,
                             can_be_optimized(),
                             idx,
                             placeholder_layout.bytes_count(),
                             get_network_id(),
                             false,
                             "internal_zero_size_placeholder",
                             true);
        }
#endif  // GPU_DEBUG_CONFIG
        return ret_mem;
    }

    auto ret_mem = get_memory_from_pool(get_network().get_engine(),
                                        get_network_id(),
                                        get_network().get_memory_pool(),
                                        *_node,
                                        layout,
                                        alloc_type,
                                        shareable,
                                        _runtime_memory_dependencies,
                                        reset,
                                        _intermediates_memory.size() > idx ? _intermediates_memory[idx].get() : nullptr,
                                        /*internal_buffer=*/true,
                                        idx);
    GPU_DEBUG_LOG << " [" << get_network().get_id() << ":" << get_node().id() << ": internal buf " << idx << "] " << alloc_type << " " << ret_mem->buffer_ptr()
                  << std::endl;
#ifdef GPU_DEBUG_CONFIG
    GPU_DEBUG_IF(get_config().get_dump_alloc_trace()) {
        const bool pooled = get_node().get_program().get_config().get_enable_memory_pool() && shareable;
        trace_allocation(get_network().get_memory_pool(),
                         *_node,
                         can_be_optimized(),
                         idx,
                         layout.bytes_count(),
                         get_network_id(),
                         pooled,
                         pooled ? "pool" : "internal_not_shareable",
                         true);
    }
#endif  // GPU_DEBUG_CONFIG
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

    // a full re-allocation supersedes anything parked by realloc_intermediates()
    for (auto& parked : _parked_intermediates) {
        if (parked != nullptr && get_node().get_program().get_config().get_enable_memory_pool()) {
            get_network().get_memory_pool().release_memory(parked.get(), get_node().get_unique_id(), id(), get_network_id());
        }
    }
    _parked_intermediates.clear();

    // allocate intermediate memory for the updated layout of buffer (0B slots get a 1B DIRECT placeholder to keep indices aligned)
    std::vector<memory::ptr> intermediates_memory;
    intermediates_memory.reserve(buffer_descs.size());
    _max_intermediates_memory_sizes.clear();
    _max_intermediates_memory_sizes.reserve(buffer_descs.size());
    for (size_t i = 0; i < buffer_descs.size(); ++i) {
        const bool shareable = !buffer_descs[i].m_lockable && buffer_descs[i].m_shareable;
        intermediates_memory.push_back(allocate_internal_buffer(buffer_descs[i].m_layout, i, reset, buffer_descs[i].m_lockable, shareable));
        _max_intermediates_memory_sizes.push_back(intermediates_memory[i]->size());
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

        kernel_arguments_data args;
        args.inputs.push_back(original_weights_memory);
        args.outputs.push_back(weights_memory);

        auto* reorder_impl = reorder_inst->get_impl();
        reorder_impl->set_arguments(*reorder_inst, args);
        inject_fault_if_armed(fault_site::weights_before_enqueue, id());
        std::vector<event::ptr> reorder_events;
        if (!constant_weights) {
            const auto weights_event = _deps[weights_idx].first->get_impl_params()->out_event;
            if (weights_event) {
                reorder_events.push_back(weights_event);
            }
        }
        add_dep_event(reorder_impl->execute(reorder_events, *reorder_inst));

        // UIA-fix B-1: cache the reordered weights only after the reorder was enqueued (a failed enqueue must not leave uninitialised weights in the cache)
        _reordered_weights_cache.add(expected_layout, weights_memory);
        GPU_DEBUG_TRACE_DETAIL << id() << ": update weights cache: " << expected_layout.to_short_string() << " cache_size=" << _reordered_weights_cache.size()
                               << "/" << _reordered_weights_cache.capacity() << std::endl;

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

primitive_inst::alloc_route primitive_inst::allocation_route(const program_node& node, size_t port, bool runtime_cbo) {
    if (port == 0) {
        if (node.is_pool_class_root() && node.can_share_buffer() && !node.is_output()) {
            // P1-B-D: the generator writes the flag on a dynamic node only for an in-place concat holder with both switches on
            if (!node.is_dynamic() || node.is_type<concatenation>()) {
                return alloc_route::POOL_AS_ROOT;
            }
        }
        // ZERO_ALLOC_MEMBER stays static-only: a dynamic predecessor edge is MAY_SUBREGION and never a zero-allocation member
        if (!node.is_dynamic() && node.has_alias_pool_root() && node.get_alias_pool_root_uid() != static_cast<uint32_t>(node.get_unique_id())) {
            return alloc_route::ZERO_ALLOC_MEMBER;
        }
    }
    // identical to the pre-P1-B-S inline predicate of allocate_output
    // UIA-3a-ii: per-port "is output" in unified_pool mode (a non-Result port of an output node may use the pool); node level otherwise
    if (!node.can_share_buffer() || runtime_cbo || port_is_alloc_output(node, port)) {
        return alloc_route::DIRECT;
    }
    return alloc_route::LEGACY_POOL;
}

bool primitive_inst::holder_layout_is_plain(const layout& l) {
    const auto& pad = l.data_padding;
    for (size_t i = 0; i < SHAPE_RANK_MAX; ++i) {
        if (pad._lower_size[i] != 0 || pad._upper_size[i] != 0) {
            return false;
        }
    }
    return l.format.block_sizes().empty();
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

#ifdef GPU_DEBUG_CONFIG
    auto trace = [&](bool pooled, const char* reason) {
        GPU_DEBUG_IF(node.get_program().get_config().get_dump_alloc_trace()) {
            trace_allocation(pool, node, impl_params.can_be_optimized(), idx, layout.bytes_count(), net_id, pooled, reason, false);
        }
    };
#endif  // GPU_DEBUG_CONFIG

    if (is_internal) {
        bool is_reorder_weights = node.is_type<reorder>() && node.as<reorder>().get_primitive()->weights_reorder_params;
        if (node.can_be_optimized() || is_reorder_weights) {
            GPU_DEBUG_LOG << "[" << node.id() << ": output]" << std::endl;
            // Use usm_device memory for weights reordering when available.
            if (is_internal && is_reorder_weights && _engine.supports_allocation(allocation_type::usm_device)) {
                alloc_type = allocation_type::usm_device;
            }
            auto mem = get_memory_from_pool(_engine, net_id, pool, node, layout, alloc_type, false, memory_dependencies, reset, curr_memory, false, idx);
            // reusable_across_network is false here, so the block is not registered in the pool
            GPU_DEBUG_CODE(trace(false, "internal_not_reusable");)
            return mem;
        }
        if ((node.is_output() && is_reorder_weights) || (!node.is_output() && node.is_type<input_layout>())) {
            reset = false;
        }
        GPU_DEBUG_LOG << "[" << node.id() << ": constant]" << std::endl;
        GPU_DEBUG_CODE(trace(false, "internal_constant");)
        return _engine.allocate_memory(layout, alloc_type, reset);
    }
    auto route = allocation_route(node, idx, impl_params.can_be_optimized());
#ifndef NDEBUG
    OPENVINO_ASSERT(route != alloc_route::ZERO_ALLOC_MEMBER, "[GPU] ", node.id(), ": a zero-allocation class member must not allocate its output");
#endif
    if (route == alloc_route::ZERO_ALLOC_MEMBER) {
        // Release builds: never reached by design; degrade to the pre-existing per-node behaviour instead of guessing. The degraded node
        // owns a private buffer that the holder constructor already replaced or will replace, so it is wasted memory, not wrong data.
        GPU_DEBUG_LOG << "[P1-B-S] zero-allocation member " << node.id() << " reached allocate_output: falling back to the legacy route" << std::endl;
        route = (!node.can_share_buffer() || impl_params.can_be_optimized() || node.is_output()) ? alloc_route::DIRECT : alloc_route::LEGACY_POOL;
    }
    [[maybe_unused]] const char* direct_reason = "bypass_pool";
    if (route == alloc_route::POOL_AS_ROOT && node.is_dynamic() && !holder_layout_is_plain(impl_params.get_output_layout(idx))) {
        // P1-B-D per-round gate: a fused holder with padding or in a blocked format has bytes nobody writes (I-B6D); a pool block could expose
        // stale data of other users there. Only ever a downgrade (like the retained runtime_cbo predicate).
        route = alloc_route::DIRECT;
        direct_reason = "bypass_pool_holder_padded";
    }
#ifndef NDEBUG
    if (route == alloc_route::POOL_AS_ROOT && node.is_dynamic()) {
        OPENVINO_ASSERT(holder_layout_is_plain(impl_params.get_output_layout(idx)), "[GPU] P1-B-D I-B6D: pooled dynamic holder ", node.id(), " has padding or a blocked format");
    }
#endif
    if (route == alloc_route::POOL_AS_ROOT) {
        // P1-B-S: the holder of a promoted in-place concat class is the only pool user of the class (restrictions were merged by the class
        // level generator). Same call as the LEGACY_POOL branch below.
        auto mem = get_memory_from_pool(_engine, net_id, pool, node, layout, alloc_type, reusable_across_network, memory_dependencies, reset, curr_memory, false, idx);
        GPU_DEBUG_CODE(trace(node.get_program().get_config().get_enable_memory_pool() && reusable_across_network,
                             reusable_across_network ? "pool_class_root" : "not_reusable");)
        return mem;
    }
    if (route == alloc_route::DIRECT) {
        GPU_DEBUG_LOG << "[" << node.id() << ": output]" << std::endl;
        // P1-L1: this node previously may have obtained a pool block (e.g. a dynamic concat that was not optimized in an earlier
        // iteration). Direct allocation bypasses the pool, so drop this node's stale user record to avoid a ghost user that
        // would keep conflicting with other nodes. release_memory is a no-op if the node is not a user of the block.
        if (curr_memory != nullptr && node.get_program().get_config().get_enable_memory_pool()) {
            pool.release_memory(curr_memory, node.get_unique_id(), node.id(), net_id);
        }
        GPU_DEBUG_CODE(trace(false, direct_reason);)
        return _engine.allocate_memory(layout, alloc_type, reset);
    }
    auto mem = get_memory_from_pool(_engine, net_id, pool, node, layout, alloc_type, reusable_across_network, memory_dependencies, reset, curr_memory, false, idx);
    GPU_DEBUG_CODE(trace(node.get_program().get_config().get_enable_memory_pool() && reusable_across_network, reusable_across_network ? "pool" : "not_reusable");)
    return mem;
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
            auto is_output = is_output_port_buffer(this, i, runtime_alloc);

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
                input_layout in_prim(port_dep_id, dep.first->get_output_layout());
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
                            in = get_node().get_dependency(dep_id).id();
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
    std::vector<fused_primitive_desc> fused_eltwise_prims;
    for (const auto& fd : fuse_descriptors) {
        if (fd.is_type<eltwise>() || fd.is_type<activation>()) {
            fused_eltwise_prims.push_back(fd);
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

    if (fused_eltwise_prims.empty()) {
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
        // ternocl_int2 folds its fused chain into the GEMM epilogue itself (see its validate_impl).
        if (!data_type_traits::is_i8_u8(get_node().get_input_layout(0).data_type) &&
            (get_node().get_selected_impl()->get_kernel_name().find("fully_connected_gpu_bf_tiled") == std::string::npos) &&
            (get_node().get_selected_impl()->get_kernel_name().find("fully_connected_gpu_bfyx_ref") == std::string::npos) &&
            (get_node().get_selected_impl()->get_kernel_name() != "ternocl_int2")) {
            LOG_AND_RETURN_FALSE(_node);
        }
    }

    const auto& out_pshape = (_use_unfused_subgraph && !get_flag(ExecutionFlags::SHAPE_CHANGED))
                                 ? _unfused_subgraph->get_primitive(get_node().id())->get_output_layout().get_partial_shape()
                                 : _impl_params->get_output_layout().get_partial_shape();
    for (auto& fd : fused_eltwise_prims) {
        auto outer_dep_idx = fd.outer_dep_start_idx;
        if (outer_dep_idx < 0) {  // no outer dep
            continue;
        }
        OPENVINO_ASSERT(fd.total_num_deps == 2, "[GPU] Unexpected count of dependencies in dynamic fusion for eltwise or activation");
        OPENVINO_ASSERT(outer_dep_idx < 0 || static_cast<int32_t>(_deps.size()) > outer_dep_idx, "[GPU] Invalid fused dependency idx");
        const auto& outer_dep = _deps[outer_dep_idx];

        const auto& outer_dep_pshape = outer_dep.first->_impl_params->get_output_layout().get_partial_shape();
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
            const auto& data_layout = outer_dep.first->_impl_params->get_output_layout();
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

    // 1. If we have static impl in the cache - use it
    if (lookup_static_impl) {
        auto cached_impl = m_static_impls_cache.get(updated_params);
        if (cached_impl) {
            return cached_impl->clone();
        }
    }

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

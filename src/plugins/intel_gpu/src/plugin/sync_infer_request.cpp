// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/plugin/sync_infer_request.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "intel_gpu/plugin/common_utils.hpp"
#include "intel_gpu/plugin/compiled_model.hpp"
#include "intel_gpu/plugin/multi_tensor_variable_state.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/remote_tensor.hpp"
#include "intel_gpu/plugin/usm_host_tensor.hpp"
#include "intel_gpu/plugin/variable_state.hpp"
#include "intel_gpu/primitives/assign.hpp"
#include "intel_gpu/primitives/condition.hpp"
#include "intel_gpu/primitives/custom_gpu_primitive.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/kv_cache.hpp"
#include "intel_gpu/primitives/loop.hpp"
#include "intel_gpu/primitives/mutable_data.hpp"
#include "intel_gpu/primitives/read_value.hpp"
#include "intel_gpu/primitives/scatter_elements_update.hpp"
#include "intel_gpu/primitives/scatter_nd_update.hpp"
#include "intel_gpu/primitives/scatter_update.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/memory_caps.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/preprocess/input_tensor_info.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "primitive_inst.h"
#include "program_node.h"

namespace {

bool is_convert_required(ov::element::Type src_et, ov::element::Type dst_et) {
    return src_et != dst_et && (dst_et != ov::element::boolean || src_et != ov::element::u8);
}

bool same_host_mem(cldnn::memory::cptr memory, const uint8_t* host_ptr) {
    const uint8_t* device_ptr =
        memory->get_allocation_type() == cldnn::allocation_type::usm_host ? static_cast<uint8_t*>(memory->get_internal_params().mem) : nullptr;
    return device_ptr == host_ptr;
}

bool is_contiguous_or_remote(const std::shared_ptr<ov::ITensor>& tensor) {
    return tensor->is_continuous() || std::dynamic_pointer_cast<ov::IRemoteTensor>(tensor) != nullptr;
}

std::shared_ptr<ov::ITensor> ensure_contiguous(const std::shared_ptr<ov::ITensor>& tensor) {
    // remote tensors do not need repacking. RemoteTensorImpl always has default strides for its shape,
    // and remote ROI tensors are copied via RemoteTensorImpl::copy_to with proper strides
    if (is_contiguous_or_remote(tensor)) {
        return tensor;
    }

    auto packed = ov::make_tensor(tensor->get_element_type(), tensor->get_shape());
    tensor->copy_to(packed);
    return packed;
}

// Some KV caches are read without their beam table (see op::KV_CACHE_REQUIRES_IDENTITY_BEAM_IDX), which is only valid
// while beam_idx keeps every row in place, i.e. without beam search. `tensor` is the whole beam_idx (a batched input is
// checked once merged); a remote one is read back.
void check_identity_beam_idx(const std::shared_ptr<ov::ITensor>& tensor, const std::string& name) {
    if (!tensor) {
        return;
    }
    const auto element_type = tensor->get_element_type();
    if (element_type != ov::element::i32 && element_type != ov::element::i64) {
        return;
    }
    auto host = tensor;
    if (std::dynamic_pointer_cast<ov::IRemoteTensor>(tensor) != nullptr) {
        host = ov::make_tensor(element_type, tensor->get_shape());
        tensor->copy_to(host);
    }
    const auto* data = host->data();
    for (size_t i = 0; i < host->get_size(); ++i) {
        const int64_t value = element_type == ov::element::i32 ? static_cast<const int32_t*>(data)[i] : static_cast<const int64_t*>(data)[i];
        OPENVINO_ASSERT(value == static_cast<int64_t>(i),
                        "[GPU] Input '",
                        name,
                        "' reorders the KV cache rows (beam search), which the sparse attention layers of this model do not support yet: "
                        "beam_idx must be [0, 1, ..., batch - 1].");
    }
}

bool byte_ranges_overlap(const void* lhs_ptr, size_t lhs_size, const void* rhs_ptr, size_t rhs_size) {
    if (lhs_ptr == nullptr || rhs_ptr == nullptr || lhs_size == 0 || rhs_size == 0) {
        return false;
    }

    const auto lhs_begin = reinterpret_cast<uintptr_t>(lhs_ptr);
    const auto rhs_begin = reinterpret_cast<uintptr_t>(rhs_ptr);
    return lhs_begin < rhs_begin ? rhs_begin - lhs_begin < lhs_size : lhs_begin - rhs_begin < rhs_size;
}

// Byte range backing a tensor for aliasing checks: host tensor -> data()/byte_size; RemoteTensorImpl
// -> cldnn memory, but only if usm_host (device pointers aren't comparable to host ones). Else {nullptr, 0}.
std::pair<const void*, size_t> tensor_alias_range(const std::shared_ptr<ov::ITensor>& tensor) {
    if (!tensor) {
        return {nullptr, 0};
    }
    if (auto remote = std::dynamic_pointer_cast<ov::intel_gpu::RemoteTensorImpl>(tensor)) {
        // get_memory() builds a reinterpreted memory object, so filter by allocation type first.
        const auto original = remote->get_original_memory();
        if (!original || original->get_allocation_type() != cldnn::allocation_type::usm_host) {
            return {nullptr, 0};
        }
        auto memory = remote->get_memory();
        if (memory && memory->get_allocation_type() == cldnn::allocation_type::usm_host) {
            return {memory->buffer_ptr(), memory->size()};
        }
        return {nullptr, 0};
    }
    if (std::dynamic_pointer_cast<ov::IRemoteTensor>(tensor)) {
        return {nullptr, 0};
    }
    return {tensor->data(), tensor->get_byte_size()};
}

inline bool all_remote_buffers(const std::vector<ov::SoPtr<ov::ITensor>>& tensors) {
    return std::all_of(tensors.begin(), tensors.end(), [](const ov::SoPtr<ov::ITensor>& tensor) {
        if (auto remote_ptr = std::dynamic_pointer_cast<ov::intel_gpu::RemoteTensorImpl>(tensor._ptr)) {
            return !remote_ptr->is_surface();
        }
        return false;
    });
}

inline bool all_remote_surfaces(const std::vector<ov::SoPtr<ov::ITensor>>& tensors) {
    return std::all_of(tensors.begin(), tensors.end(), [](const ov::SoPtr<ov::ITensor>& tensor) {
        if (auto remote_ptr = std::dynamic_pointer_cast<ov::intel_gpu::RemoteTensorImpl>(tensor._ptr)) {
            return remote_ptr->is_surface();
        }
        return false;
    });
}

inline bool all_host_tensors(const std::vector<ov::SoPtr<ov::ITensor>>& tensors) {
    return std::all_of(tensors.begin(), tensors.end(), [](const ov::SoPtr<ov::ITensor>& tensor) {
        return std::dynamic_pointer_cast<ov::intel_gpu::RemoteTensorImpl>(tensor._ptr) == nullptr;
    });
}

cldnn::data_types data_type_for_remote_tensor(ov::element::Type t) {
    switch (t) {
    case ov::element::Type_t::f64:
        return cldnn::data_types::f32;
    case ov::element::Type_t::u64:
        return cldnn::data_types::i32;
    case ov::element::Type_t::boolean:
        return cldnn::data_types::u8;
    default:
        return t;
    }
}

bool is_verified_readonly_input_node(const cldnn::network& network, const std::string& internal_name) {
    auto prim_inst = network.get_primitive(internal_name);
    if (!prim_inst) {
        return false;
    }

    const auto is_disallowed_type = [](cldnn::primitive_type_id t) {
        return t == cldnn::assign::type_id() ||
               t == cldnn::mutable_data::type_id() ||
               t == cldnn::kv_cache::type_id() ||
               t == cldnn::scatter_update::type_id() ||
               t == cldnn::scatter_nd_update::type_id() ||
               t == cldnn::scatter_elements_update::type_id() ||
               t == cldnn::loop::type_id() ||
               t == cldnn::condition::type_id() ||
               t == cldnn::custom_gpu_primitive::type_id();
    };

    if (prim_inst->has_node()) {
        const auto& input_node = prim_inst->get_node();
        if (!input_node.is_type<cldnn::input_layout>() || input_node.can_be_optimized() || input_node.is_output() ||
            input_node.can_share_buffer()) {
            return false;
        }
        std::unordered_set<const cldnn::program_node*> visited;
        std::vector<const cldnn::program_node*> stack{&input_node};
        while (!stack.empty()) {
            const auto* curr = stack.back();
            stack.pop_back();
            for (const auto* user : curr->get_users()) {
                if (!user || !visited.insert(user).second) {
                    continue;
                }
                if (user->is_output() || is_disallowed_type(user->type())) {
                    return false;
                }
                if (auto u_inst = network.get_primitive(user->id()); u_inst && u_inst->has_mutable_input()) {
                    return false;
                }
                if (user->can_be_optimized()) {
                    stack.push_back(user);
                }
            }
        }
        return true;
    }

    if (prim_inst->type() != cldnn::input_layout::type_id() || prim_inst->can_be_optimized() || prim_inst->is_output() ||
        prim_inst->can_share_buffer()) {
        return false;
    }
    std::unordered_set<const cldnn::primitive_inst*> visited_insts;
    std::vector<const cldnn::primitive_inst*> inst_stack{prim_inst.get()};
    while (!inst_stack.empty()) {
        const auto* curr = inst_stack.back();
        inst_stack.pop_back();
        for (const auto* user : curr->get_user_insts()) {
            if (!user || !visited_insts.insert(user).second) {
                continue;
            }
            if (user->is_output() || user->has_mutable_input() || is_disallowed_type(user->type())) {
                return false;
            }
            if (user->can_be_optimized()) {
                inst_stack.push_back(user);
            }
        }
    }
    return true;
}

}  // namespace

namespace ov::intel_gpu {

// ----------------------------------------------------------------------------------------------- //
// -------------- ThreadSafeVariableStateWrapper (see issue #36458) ----------------------------- //
// ----------------------------------------------------------------------------------------------- //

ThreadSafeVariableStateWrapper::ThreadSafeVariableStateWrapper(std::shared_ptr<ov::IVariableState> state, std::shared_ptr<Graph> graph)
    : ov::IVariableState(state->get_name()),
      m_state(std::move(state)),
      m_graph(std::move(graph)) {}

void ThreadSafeVariableStateWrapper::reset() {
    // Acquire the same mutex that infer() holds during shape inference
    // to prevent concurrent modification of variable state layouts.
    std::lock_guard<std::mutex> lk(m_graph->get_mutex());
    m_state->reset();
}

void ThreadSafeVariableStateWrapper::set_state(const ov::SoPtr<ov::ITensor>& state) {
    std::lock_guard<std::mutex> lk(m_graph->get_mutex());
    m_state->set_state(state);
}

ov::SoPtr<ov::ITensor> ThreadSafeVariableStateWrapper::get_state() const {
    std::lock_guard<std::mutex> lk(m_graph->get_mutex());
    return m_state->get_state();
}

// ----------------------------------------------------------------------------------------------- //
// ---------------------------- OpenVINO API impl ------------------------------------------------ //
// ----------------------------------------------------------------------------------------------- //

SyncInferRequest::SyncInferRequest(const std::shared_ptr<const CompiledModel>& compiled_model)
    : ov::ISyncInferRequest(compiled_model),
      m_graph(compiled_model->get_graph(0)),
      m_context(std::static_pointer_cast<RemoteContextImpl>(compiled_model->get_context_impl())),
      m_shape_predictor(new cldnn::ShapePredictor(&m_graph->get_engine(), m_graph->get_config().get_shape_predictor_settings())),
      m_enable_profiling(m_graph->get_config().get_enable_profiling()),
      m_use_external_queue(m_graph->use_external_queue()),
      m_itt_infer_request_str("SyncInferenceGPU::infer::" + std::string(compiled_model->get_model_name())) {
    init_mappings();
    allocate_inputs();
    allocate_outputs();
    allocate_states();
}

SyncInferRequest::~SyncInferRequest() {
    try {
        // Clear the network's non-owning pointers to our OutputMemoryBlocks
        // before they are destroyed, to prevent dangling pointers.
        if (!m_output_memory_blocks.empty()) {
            std::lock_guard<std::mutex> lk(m_graph->get_mutex());
            auto network = m_graph->get_network();
            if (network) {
                network->clear_output_memory_blocks();
            }
        }
    } catch (const std::exception& ex) {
        GPU_DEBUG_LOG << "[GPU] ~SyncInferRequest: failed to clear output memory blocks: " << ex.what() << std::endl;
    } catch (...) {
        GPU_DEBUG_LOG << "[GPU] ~SyncInferRequest: failed to clear output memory blocks: unknown exception" << std::endl;
    }
}

void SyncInferRequest::infer() {
    // String can be constructed once in the constructor
    OV_ITT_SCOPED_TASK_BASE(itt::domains::intel_gpu_inference, m_itt_infer_request_str.c_str());
    setup_stream_graph();
    std::lock_guard<std::mutex> lk(m_graph->get_mutex());
    enqueue();
    wait();
}

std::vector<ov::ProfilingInfo> SyncInferRequest::get_profiling_info() const {
    OPENVINO_ASSERT(m_enable_profiling, "[GPU] Profiling data was not collected: please check that ov::enable_profiling property was set to true");
    return m_graph->get_profiling_info();
}

std::vector<ov::SoPtr<ov::IVariableState>> SyncInferRequest::query_state() const {
    std::vector<ov::SoPtr<ov::IVariableState>> ret{};
    for (const auto& pair : m_variables) {
        // Wrap each variable state with a thread-safe proxy that acquires the
        // graph mutex before reset()/set_state(), preventing concurrent
        // modification during shape inference on sibling InferRequests.
        // See: https://github.com/openvinotoolkit/openvino/issues/36458
        ret.emplace_back(std::make_shared<ThreadSafeVariableStateWrapper>(pair.second, m_graph), nullptr);
    }
    return ret;
}

void SyncInferRequest::set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "SyncInferRequest::set_tensor");
    const auto& port_info = find_port(port);
    size_t port_index = port_info.idx;
    const auto& shape = port.get_partial_shape();

    OPENVINO_ASSERT(tensor != nullptr, "[GPU] Failed to set empty tensor to port with index: \'", port_index, "\'");
    OPENVINO_ASSERT(port.get_element_type() == tensor->get_element_type(),
                    "[GPU] Mismatch tensor and port type: ",
                    port.get_element_type(),
                    " vs ",
                    tensor->get_element_type());
    OPENVINO_ASSERT(shape.compatible(ov::PartialShape(tensor->get_shape())) || tensor->get_shape() == ov::Shape{0} || port.get_partial_shape().is_dynamic(),
                    "[GPU] The tensor size is not equal to model, can't set input tensor with index: ",
                    port_index,
                    ", because model input (shape=",
                    shape,
                    ") and tensor (shape=",
                    tensor->get_shape(),
                    ") are incompatible");

    auto update_tensors_maps = [](size_t port_index,
                                  std::unordered_map<size_t, ov::intel_gpu::TensorWrapper>& user_tensors,
                                  std::unordered_map<size_t, ov::intel_gpu::TensorWrapper>& plugin_tensors,
                                  const ov::SoPtr<ov::ITensor>& tensor) {
        auto current_tensor_owner = user_tensors[port_index].owner;
        auto is_same_tensor = user_tensors[port_index].ptr == tensor._ptr;

        // Keep PLUGIN as a tensor owner if current user's tensor owner is PLUGIN and underlying tensor pointer is not changed
        auto new_tensor_owner = current_tensor_owner == TensorOwner::PLUGIN && is_same_tensor ? TensorOwner::PLUGIN : TensorOwner::USER;

        user_tensors[port_index] = {tensor._ptr, new_tensor_owner};

        // We need to properly handle PLUGIN -> USER ownership change to prevent invalid PLUGIN's ush_host buffer sharing,
        // so remove plugin's tensor to reallocate it in prepare_input() method
        if (current_tensor_owner == TensorOwner::PLUGIN && new_tensor_owner == TensorOwner::USER) {
            if ((plugin_tensors.count(port_index) != 0U) && std::dynamic_pointer_cast<RemoteTensorImpl>(plugin_tensors[port_index].ptr)->is_shared()) {
                plugin_tensors.erase(plugin_tensors.find(port_index));
            }
        }
    };

    bool is_input = port_info.type == ov::ISyncInferRequest::FoundPort::Type::INPUT;
    if (is_input) {
        auto inputs = m_user_inputs.write();
        update_tensors_maps(port_index, *inputs, m_plugin_inputs, tensor);
        m_bound_remote_inputs.erase(port_index);
        if (auto cache_it = m_input_upload_caches.find(port_index); cache_it != m_input_upload_caches.end()) {
            cache_it->second.last_queried_tensor = nullptr;
            cache_it->second.last_queried_host_ptr = nullptr;
            cache_it->second.dst_buffer_ptr = nullptr;
        }
    } else {
        auto outputs = m_user_outputs.write();
        update_tensors_maps(port_index, *outputs, m_plugin_outputs, tensor);
    }

    ov::ISyncInferRequest::set_tensor(port, tensor);
}

void SyncInferRequest::set_tensors_impl(const ov::Output<const ov::Node> port, const std::vector<ov::SoPtr<ov::ITensor>>& tensors) {
    if (tensors.size() == 1) {
        set_tensor(port, tensors[0]);
        return;
    }
    const auto& port_info = find_port(port);
    bool is_input = port_info.type == ov::ISyncInferRequest::FoundPort::Type::INPUT;
    OPENVINO_ASSERT(is_input, "[GPU] set_tensors_impl is not supported for output port");

    bool is_remote = all_remote_buffers(tensors) || all_remote_surfaces(tensors);
    bool is_host = all_host_tensors(tensors);

    OPENVINO_ASSERT(is_host || is_remote, "[GPU] Incorrect input blobs. All blobs must be of the same type");

    size_t port_index = port_info.idx;
    OPENVINO_ASSERT(m_input_ports_map.count(port_index) != 0, "[GPU] Cannot find input tensors for port ", port, " with index ", port_index);
    if (auto cache_it = m_input_upload_caches.find(port_index); cache_it != m_input_upload_caches.end()) {
        cache_it->second.last_queried_tensor = nullptr;
        cache_it->second.last_queried_host_ptr = nullptr;
        cache_it->second.dst_buffer_ptr = nullptr;
    }
    const auto& tensor = m_input_ports_map.at(port_index).get_tensor_ptr();
    m_batched_tensors[tensor] = tensors;
}

ov::SoPtr<ov::ITensor> SyncInferRequest::get_tensor(const ov::Output<const ov::Node>& port) const {
    const auto& port_info = find_port(port);
    bool is_input = port_info.type == ov::ISyncInferRequest::FoundPort::Type::INPUT;
    size_t port_index = port_info.idx;
    if (is_input) {
        std::shared_ptr<ov::ITensor> tensor_ptr;
        {
            auto inputs = m_user_inputs.read();
            auto it = inputs->find(port_index);
            OPENVINO_ASSERT(it != inputs->end(), "[GPU] Input tensor with index ", port_index, " is not found");
            tensor_ptr = it->second.ptr;
        }
        // Materialize the reserved slot on first access.
        if (!tensor_ptr) {
            ensure_input_allocated(port_index);
            GPU_DEBUG_LOG << "[lazy alloc] input " << port_index << " shape: " << port.get_partial_shape() << " allocated at get_tensor" << std::endl;
            auto inputs = m_user_inputs.read();
            tensor_ptr = inputs->at(port_index).ptr;
        }
        return {tensor_ptr, nullptr};
    }
    {
        auto outputs = m_user_outputs.read();
        OPENVINO_ASSERT(outputs->count(port_index) == 1,
                        "[GPU] Output tensor with index ", port_index, " is not found");
    }
    // Materialize the reserved slot on first access.
    ensure_output_allocated(port_index);
    auto outputs = m_user_outputs.read();
    return {outputs->at(port_index).ptr, nullptr};
}

void SyncInferRequest::check_tensors() const {
    const auto& inputs = get_compiled_model()->inputs();
    for (size_t i = 0; i < inputs.size(); i++) {
        if (!is_batched_input(inputs[i])) {
            // Skip not-yet-materialized lazy slots.
            const bool not_allocated = [&] {
                auto inputs = m_user_inputs.read();
                auto it = inputs->find(i);
                return it != inputs->end() && !it->second.ptr;
            }();
            if (not_allocated) {
                continue;
            }
            check_tensor(inputs[i], get_tensor_ptr(inputs[i]));
        }
    }
    const auto& outputs = get_compiled_model()->outputs();
    for (size_t i = 0; i < outputs.size(); i++) {
        auto user_outputs = m_user_outputs.read();
        const auto it = user_outputs->find(i);
        if (it != user_outputs->end() && !it->second.ptr) {
            continue;
        }

        check_tensor(outputs[i], get_tensor_ptr(outputs[i]));
    }
}

// ----------------------------------------------------------------------------------------- //
// ---------------------------- internal pipeline stages ----------------------------------- //
// ----------------------------------------------------------------------------------------- //
void SyncInferRequest::set_task_executor(const std::shared_ptr<ov::threading::ITaskExecutor>& task_executor) {
    m_stream_executor = std::dynamic_pointer_cast<ov::threading::IStreamsExecutor>(task_executor);
}

void SyncInferRequest::enqueue_notify() {
    m_graph->wait(Graph::Stage::EXECUTE);
    enqueue();
}

void SyncInferRequest::wait_notify() {
    wait();
    m_graph->notify(Graph::Stage::EXECUTE);
}

void SyncInferRequest::enqueue() {
    int64_t network_enqueue_time = 0;
    auto enqueue_start = std::chrono::high_resolution_clock::now();

    // set input and output memory from request blob maps
    // into the network object primitives
    std::vector<cldnn::event::ptr> dependencies;

    // Collect host-side input pointers during the input preparation loop so
    // we can later detect when a user feeds the previous output back as input
    // (double-buffer alias detection).  Only non-remote tensors have valid host
    // pointers; remote tensors live in device memory and can never alias a
    // USM-host output block.
    std::unordered_set<const void*> input_host_ptrs;
    const bool need_alias_detection = !m_output_memory_blocks.empty();

    for (const auto& it : m_input_ports_map) {
        size_t port_idx = it.first;
        const auto& port = it.second;

        const bool is_batched = m_batched_tensors.count(port.get_tensor_ptr()) > 0;

        // Materialize a reserved lazy input slot before inference.
        if (!is_batched) {
            bool needs_alloc = false;
            {
                auto inputs = m_user_inputs.read();
                auto uit = inputs->find(port_idx);
                needs_alloc = uit != inputs->end() && !uit->second.ptr;
            }
            if (needs_alloc) {
                ensure_input_allocated(port_idx);
                GPU_DEBUG_LOG << "[lazy alloc] input " << port_idx << " shape: " << port.get_partial_shape() << " allocated at enqueue" << std::endl;
            }
        }

        if (is_batched) {
            auto events = prepare_batched_input(port_idx, port, m_batched_tensors.at(port.get_tensor_ptr()));
            std::move(events.begin(), events.end(), std::back_inserter(dependencies));
        } else {
            cldnn::primitive_id internal_name = m_graph->input_port_index_to_internal(port_idx)[0];
            TensorWrapper user_tensor;
            {
                auto inputs = m_user_inputs.read();
                user_tensor = inputs->at(port_idx);
            }
            // ensure user tensor is contiguous
            const auto contiguous_tensor = ensure_contiguous(user_tensor.ptr);
            const bool is_repacked = contiguous_tensor != user_tensor.ptr;
            if (is_repacked) {
                user_tensor = {contiguous_tensor, TensorOwner::PLUGIN};
            }
            if (m_identity_beam_idx_inputs.count(internal_name) != 0) {
                check_identity_beam_idx(user_tensor.ptr, internal_name);
            }
            // Requests on one stream share the network, so the memory bound to the network input is compared too
            auto network = m_graph->get_network();
            auto bound = m_bound_remote_inputs.find(port_idx);
            const bool already_bound = bound != m_bound_remote_inputs.end() && bound->second.user_tensor == user_tensor.ptr &&
                                       user_tensor.ptr->get_shape() == port.get_shape() &&
                                       bound->second.user_tensor->get_original_memory() == bound->second.user_memory.lock() &&
                                       !bound->second.memory.expired() && network->get_output_memory(internal_name) == bound->second.memory.lock();
            if (!already_bound) {
                m_bound_remote_inputs.erase(port_idx);
                auto events = prepare_input(internal_name, port_idx, port, user_tensor, is_repacked);
                auto remote_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(user_tensor.ptr);
                if (remote_tensor && events.empty() && !is_repacked && port.get_partial_shape().is_static() &&
                    !is_convert_required(remote_tensor->get_element_type(), convert_to_supported_device_type(remote_tensor->get_element_type()))) {
                    m_bound_remote_inputs[port_idx] = {remote_tensor, remote_tensor->get_original_memory(), network->get_output_memory(internal_name)};
                }
                std::move(events.begin(), events.end(), std::back_inserter(dependencies));
            }
        }

        if (need_alias_detection) {
            TensorWrapper wrapper;
            {
                auto inputs = m_user_inputs.read();
                wrapper = inputs->at(port_idx);
            }
            if (wrapper.ptr && !std::dynamic_pointer_cast<IRemoteTensor>(wrapper.ptr)) {
                if (auto* p = wrapper.ptr->data()) {
                    input_host_ptrs.insert(p);
                }
            }
        }
    }

    // Double buffering: detect when an input tensor aliases an output memory
    // block — i.e. the user fed the previous output back as input.  Switch the
    // aliased block to its alternate buffer so the kernel writes to a different
    // location than the one being read as input.
    if (!m_output_memory_blocks.empty() && !input_host_ptrs.empty()) {
        auto network = m_graph->get_network();
        for (auto& [idx, block] : m_output_memory_blocks) {
            if ((block->rawPtr() != nullptr) && (input_host_ptrs.count(block->rawPtr()) != 0U)) {
                block->nextMemory();
                network->invalidate_ext_block_compute_nodes(m_output_names_map.at(idx));
                GPU_DEBUG_TRACE_DETAIL << "Output block [" << idx << "]: input aliases output - switching to alternate buffer" << std::endl;
            }
        }
    }

    m_input_alias_ranges_valid = false;
    for (const auto& it : m_output_ports_map) {
        size_t port_idx = it.first;
        const auto& port = it.second;

        // Materialize any deferred output slot the user did not provide via set_tensor().
        ensure_output_allocated(port_idx);
        TensorWrapper user_output;
        {
            auto outputs = m_user_outputs.read();
            user_output = outputs->at(port_idx);
        }
        auto events = prepare_output(port_idx, port, user_output);
        std::move(events.begin(), events.end(), std::back_inserter(dependencies));
    }

    auto network = m_graph->get_network();
    for (const auto& it : m_variables) {
        const auto& name = it.first;
        const auto& variable = it.second;
        if (network->has_variable(name)) {
            const auto& prev_var = network->get_variable(name);
            if (prev_var.get_memory() == variable->get_memory()) {
                network->set_reuse_variable_mem(true);
                continue;
            }
        }
        network->set_reuse_variable_mem(false);
        prepare_state(name, variable);
    }

    network->set_shape_predictor(m_shape_predictor);

    m_internal_outputs.clear();

    auto network_enqueue_start = std::chrono::high_resolution_clock::now();
    m_internal_outputs = network->execute(dependencies);
    auto network_enqueue_end = std::chrono::high_resolution_clock::now();

    [[maybe_unused]] const auto& config = network->get_config();

    // If dump layers path is set, only runs first inference.
    GPU_DEBUG_IF(!config.get_dump_tensors_path().empty() && config.get_dump_iterations().empty()) {
        GPU_DEBUG_INFO << "Only run first inference to dump layers." << std::endl;
        exit(0);
    }

    auto enqueue_end = std::chrono::high_resolution_clock::now();
    GPU_DEBUG_IF(config.get_host_time_profiling()) {
        network_enqueue_time = std::chrono::duration_cast<std::chrono::microseconds>(network_enqueue_end - network_enqueue_start).count();

        const uint64_t total_time = std::chrono::duration_cast<std::chrono::microseconds>(enqueue_end - enqueue_start).count();
        const uint64_t inputs_processing = total_time - network_enqueue_time;

        HostTimeProfilingEntry entry;
        entry.inputs_processing = inputs_processing;
        entry.enqueue = network_enqueue_time;

        m_graph->host_exec_times.push_back(entry);
    }
}

void SyncInferRequest::wait() {
    OV_ITT_SCOPED_TASK_BASE(itt::domains::intel_gpu_inference, "SyncInferenceGPU::wait");
    OPENVINO_ASSERT(!m_internal_outputs.empty(), "[GPU] Inference was not started!\n");

    int64_t sync_total_time = 0;
    auto wait_start = std::chrono::high_resolution_clock::now();

    auto& network = *m_graph->get_network();

    // wait for completion & collect outputs as requested by the model
    // for in_order_queue, it is enough to call finish only once
    bool do_sync_per_output = network.get_stream().get_queue_type() != QueueTypes::in_order;
    if (!do_sync_per_output) {
        auto sync_start = std::chrono::high_resolution_clock::now();
        network.get_stream().finish();
        auto sync_end = std::chrono::high_resolution_clock::now();

        GPU_DEBUG_IF(true)
        sync_total_time = std::chrono::duration_cast<std::chrono::microseconds>(sync_end - sync_start).count();
    }

    std::vector<cldnn::event::ptr> copy_events;

    for (const auto& it : m_output_ports_map) {
        size_t port_idx = it.first;
        const auto& port = it.second;
        cldnn::primitive_id internal_name = m_output_names_map.at(port_idx);

        auto sync_start = std::chrono::high_resolution_clock::now();
        cldnn::memory::ptr output_memory = m_internal_outputs.at(internal_name).get_memory(do_sync_per_output);
        auto sync_end = std::chrono::high_resolution_clock::now();
        GPU_DEBUG_IF(do_sync_per_output) {
            sync_total_time += std::chrono::duration_cast<std::chrono::microseconds>(sync_end - sync_start).count();
        }

        auto output_layout = m_internal_outputs.at(internal_name).get_layout();

        if (output_memory) {
            OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "SyncInferRequest::wait::reinterpret_memory");
            OPENVINO_ASSERT(!output_memory->get_layout().data_padding, "[GPU] Unexpected padding in output buffer");
            output_memory = m_graph->get_engine().reinterpret_buffer(*output_memory, output_layout);
            GPU_DEBUG_TRACE_DETAIL << internal_name << " model output with index " << port_idx << ": " << output_memory->buffer_ptr() << std::endl;
        }

        TensorWrapper output_tensor_wrapper;
        {
            auto outputs = m_user_outputs.read();
            OPENVINO_ASSERT(outputs->count(port_idx) > 0,
                            "[GPU] Output index ", port_idx, " is not found in output tensors map");
            output_tensor_wrapper = outputs->at(port_idx);
        }
        auto output_tensor = output_tensor_wrapper.ptr;
        auto remote_tensor_impl_ptr = std::dynamic_pointer_cast<RemoteTensorImpl>(output_tensor);
        auto iremote_tensor_ptr = std::dynamic_pointer_cast<IRemoteTensor>(output_tensor);
        bool is_remote_tensor_impl = remote_tensor_impl_ptr != nullptr;
        bool is_generic_remote = iremote_tensor_ptr != nullptr && remote_tensor_impl_ptr == nullptr;
        bool is_dynamic = port.get_partial_shape().is_dynamic();

        if (is_remote_tensor_impl || is_generic_remote) {
            GPU_DEBUG_TRACE_DETAIL << internal_name << " handle output tensor (remote) with index: " << port_idx << ": "
                                   << remote_tensor_impl_ptr->get_original_memory_buf_ptr() << std::endl;
        } else {
            GPU_DEBUG_TRACE_DETAIL << internal_name << " handle output tensor (host) with index: " << port_idx << ": " << output_tensor->data() << std::endl;
        }

        OPENVINO_ASSERT(output_tensor_wrapper.owner == TensorOwner::PLUGIN || is_dynamic || output_tensor_wrapper.actual_size >= output_memory->size(),
                        "[GPU] Output port is static and output tensor set by user has smaller size (",
                        output_tensor->get_byte_size(),
                        ") ",
                        "than required (",
                        output_memory->size(),
                        ")");

        bool need_output_update = output_layout.bytes_count() == 0 || (output_memory && output_tensor->get_byte_size() != output_memory->size());

        // Check shape is changed when size between output_tensor and output_memory are same.
        if (!need_output_update) {
            auto output_layout_shape = output_layout.get_shape();
            auto output_tensor_shape = output_tensor->get_shape();
            if (!output_layout_shape.empty() && !output_tensor_shape.empty()) {
                if (output_layout_shape != output_tensor_shape) {
                    need_output_update = true;
                }
            }
        }

        if (need_output_update) {
            OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "SyncInferRequest::wait::update_output");
            auto mem_shape = output_layout.get_shape();
            // In case of old shape infer we need to shrink out tensor shape to avoid redudnant dimensions that occur due to rank extension
            // For new shape infer this shouldn't happen, thus remove that WA once we migrate to ngraph-based shape infer for all cases
            if (!m_graph->get_config().get_allow_new_shape_infer()) {
                OPENVINO_ASSERT(port.get_partial_shape().is_static(), "[GPU] Unexpected dynamic shape for legacy shape inference");
                OPENVINO_ASSERT(ov::shape_size(port.get_shape()) == ov::shape_size(mem_shape), "[GPU] Unexpected elements count for output tensor");
                mem_shape = port.get_shape();
            }
            if (is_dynamic) {
                bool need_reallocate = true;
                auto usm_host_tensor = std::dynamic_pointer_cast<USMHostTensor>(output_tensor);

                // Zero-copy path: if we have an OutputMemoryBlock for this output,
                // the block already owns the memory that the GPU wrote into.
                // Update the USMHostTensor's backing memory to point to the block's buffer.
                auto block_it = m_output_memory_blocks.find(port_idx);
                if (block_it != m_output_memory_blocks.end() && block_it->second->memory() && usm_host_tensor &&
                    output_tensor_wrapper.owner == TensorOwner::PLUGIN) {
                    auto block_mem = block_it->second->memory();
                    auto* impl = usm_host_tensor->get_impl().get();
                    // Update the backing memory to match the block's current buffer and actual data size
                    impl->set_memory(block_mem, output_memory->count());
                    need_reallocate = false;
                } else if (usm_host_tensor && output_memory) {
                    need_reallocate = usm_host_tensor->get_impl()->get_original_memory()->size() < output_memory->size();
                } else if (!is_remote_tensor_impl && output_memory) {
                    need_reallocate = output_tensor_wrapper.actual_size < output_memory->size();
                } else if (is_remote_tensor_impl && output_memory) {
                    need_reallocate = false;
                }

                if (need_reallocate) {
                    std::string internal_name = m_output_names_map.at(port_idx);
                    auto actual_memory_shape =
                        predict_shape(internal_name,
                                      cldnn::layout(mem_shape, output_tensor->get_element_type(), cldnn::format::get_default_format(mem_shape.size())),
                                      *m_shape_predictor);
                    output_tensor->set_shape(actual_memory_shape);
                }
            }

            output_tensor->set_shape(mem_shape);
        }

        // mapping remote blobs not needed -
        // let the user take care of them explicitly
        if (!is_remote_tensor_impl && output_memory) {
            if (!is_generic_remote) {
                auto* dst_ptr = static_cast<uint8_t*>(output_tensor->data());
                bool same_mem = same_host_mem(output_memory, dst_ptr);
                if (!same_mem && output_memory->size()) {
                    GPU_DEBUG_TRACE_DETAIL << internal_name << " with index " << port_idx << " copy from: " << output_memory->buffer_ptr() << " to "
                                           << (!is_remote_tensor_impl ? output_tensor->data() : remote_tensor_impl_ptr->get_original_memory_buf_ptr())
                                           << std::endl;
                    if (auto ev = copy_output_data(output_memory, *output_tensor)) {
                        copy_events.push_back(ev);
                    }
                }
            } else {
                OPENVINO_ASSERT(!is_dynamic, "[GPU] Unsupported RemoteTensor type for dynamic output");

                auto plugin_tensor = m_plugin_outputs.at(port_idx);
                if (is_convert_required(plugin_tensor.ptr->get_element_type(), iremote_tensor_ptr->get_element_type())) {
                    auto& stream = m_graph->get_network()->get_stream();
                    convert_and_copy(plugin_tensor.ptr.get(), iremote_tensor_ptr.get(), stream);
                } else {
                    iremote_tensor_ptr->copy_from(plugin_tensor.ptr);
                }
            }
        } else if (is_remote_tensor_impl && is_dynamic) {
            auto& stream = m_graph->get_network()->get_stream();
            auto user_mem = remote_tensor_impl_ptr->get_original_memory();
            if (!m_graph->get_engine().is_the_same_buffer(*output_memory, *user_mem)) {
                copy_events.push_back(output_memory->copy_to(stream, *user_mem, false));
            }
        }
    }

    if (!copy_events.empty()) {
        auto& stream = network.get_stream();
        if (stream.get_queue_type() == QueueTypes::in_order) {
            // wait only the last one
            stream.wait_for_events({copy_events.back()});
        } else {
            stream.wait_for_events(copy_events);
        }
    }

    network.reset_output_remote_memory_ptrs();

    // finally collect profiling info
    if (m_enable_profiling) {
        m_graph->update_profiling_info();
    }

    auto wait_end = std::chrono::high_resolution_clock::now();
    GPU_DEBUG_IF(m_graph->get_config().get_host_time_profiling()) {
        auto& exec_time_info = m_graph->host_exec_times.back();

        const uint64_t total_time = std::chrono::duration_cast<std::chrono::microseconds>(wait_end - wait_start).count();
        const uint64_t outputs_processing_time = total_time - sync_total_time;

        exec_time_info.wait = sync_total_time;
        exec_time_info.outputs_processing = outputs_processing_time;
    }
}

// ----------------------------------------------------------------------------------------- //
// ---------------------------- internal utils --------- ----------------------------------- //
// ----------------------------------------------------------------------------------------- //
void SyncInferRequest::setup_stream_graph() {
    int stream_id = 0;
    const auto& stream_graphs = std::static_pointer_cast<const CompiledModel>(get_compiled_model())->get_graphs();
    if (nullptr != m_stream_executor) {
        stream_id = m_stream_executor->get_stream_id();
        auto num_graphs = stream_graphs.size();
        stream_id = stream_id % num_graphs;
    }

    auto new_graph = stream_graphs[stream_id];
    // When switching to a different graph, clear the old graph's non-owning pointers
    // to our OutputMemoryBlocks to prevent dangling pointers and stale associations.
    if (new_graph != m_graph) {
        if (!m_output_memory_blocks.empty()) {
            std::lock_guard<std::mutex> lk(m_graph->get_mutex());
            auto network = m_graph->get_network();
            if (network) {
                network->clear_output_memory_blocks();
            }
        }
        for (auto& kv : m_input_upload_caches) {
            kv.second.readonly_checked = false;
            kv.second.verified_readonly_input = false;
        }
    }
    m_graph = new_graph;
}

std::shared_ptr<ov::ITensor> SyncInferRequest::create_host_tensor(const ov::PartialShape& port_shape, const ov::element::Type& port_element_type) const {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "SyncInferRequest::create_host_tensor");
    return m_context->create_host_tensor(port_element_type, get_tensor_shape(port_shape))._ptr;
}

std::shared_ptr<ov::ITensor> SyncInferRequest::create_device_tensor(const ov::PartialShape& port_shape,
                                                                    ov::element::Type element_type,
                                                                    bool need_lockable_memory) const {
    TensorType tensor_type = TensorType::BT_EMPTY;
    if (m_graph->get_engine().use_unified_shared_memory()) {
        tensor_type = need_lockable_memory ? TensorType::BT_USM_HOST_INTERNAL : TensorType::BT_USM_DEVICE_INTERNAL;
    } else {
        tensor_type = TensorType::BT_BUF_INTERNAL;
    }

    // Create OpenCL buffer for PVC if lockable memory is needed due to performance issue with usm host
    if (!can_use_usm_host(m_graph->get_engine(), total_output_bytes) && need_lockable_memory) {
        tensor_type = TensorType::BT_BUF_INTERNAL;
    }

    return std::make_shared<RemoteTensorImpl>(m_context, get_tensor_shape(port_shape), ::data_type_for_remote_tensor(element_type), tensor_type);
}

TensorWrapper SyncInferRequest::create_or_share_device_tensor(const TensorWrapper& user_tensor_wrapper,
                                                              const std::string& name,
                                                              const ov::PartialShape& port_pshape,
                                                              ov::element::Type element_type,
                                                              bool need_lockable_mem) const {
    auto& engine = m_graph->get_engine();
    auto user_tensor = user_tensor_wrapper.ptr;
    auto tensor_shape = user_tensor->get_shape();
    bool is_dynamic = port_pshape.is_dynamic();
    OPENVINO_ASSERT(std::dynamic_pointer_cast<RemoteTensorImpl>(user_tensor) == nullptr, "[GPU] Unexpected remote tensor");
    auto usm_host_tensor = std::dynamic_pointer_cast<USMHostTensor>(user_tensor);
    auto generic_remote_tensor = std::dynamic_pointer_cast<IRemoteTensor>(user_tensor);

    // Note: currently, using USM Host memory for dGPUs in some scenarios (LLMs) leads to performance degradation,
    // so apply wider USM Host memory type detection only for iGPUs
    auto user_tensor_mem_type = !generic_remote_tensor ? engine.detect_usm_allocation_type(user_tensor->data()) : cldnn::allocation_type::unknown;
    auto usm_host_raw_ptr = engine.get_device_info().dev_type == cldnn::device_type::integrated_gpu && user_tensor_mem_type == cldnn::allocation_type::usm_host;

    bool can_share =
        !is_convert_required(user_tensor->get_element_type(), element_type) && can_use_usm_host(engine, total_output_bytes) && !generic_remote_tensor;

    if (usm_host_tensor && can_share && m_context == usm_host_tensor->get_impl()->get_context()) {
        return {usm_host_tensor->get_impl(), user_tensor_wrapper.owner};
    }
    if (usm_host_raw_ptr && can_share) {
        return {std::make_shared<RemoteTensorImpl>(m_context,
                                                   user_tensor->get_shape(),
                                                   ::data_type_for_remote_tensor(element_type),
                                                   TensorType::BT_USM_SHARED,
                                                   user_tensor->data()),
                TensorOwner::USER};
    }

    auto actual_memory_shape = tensor_shape;
    if (is_dynamic) {
        actual_memory_shape =
            predict_shape(name, cldnn::layout(tensor_shape, element_type, cldnn::format::get_default_format(tensor_shape.size())), *m_shape_predictor);
    }

    return {create_device_tensor(actual_memory_shape, element_type, need_lockable_mem), TensorOwner::PLUGIN};
}

cldnn::event::ptr SyncInferRequest::copy_output_data(cldnn::memory::ptr src, ov::ITensor& dst) const {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "SyncInferRequest::copy_output_data");
    OPENVINO_ASSERT(src->count() <= dst.get_size(),
                    "[GPU] Unexpected elements count of dst tensor: ",
                    "expected at least ",
                    src->count(),
                    ", but ",
                    "only ",
                    dst.get_size(),
                    " got");

    const auto& layout = src->get_layout();
    auto& stream = m_graph->get_network()->get_stream();

    if (is_convert_required(layout.data_type, dst.get_element_type())) {
        convert_and_copy(src, &dst, stream);
        return nullptr;
    }
    return src->copy_to(stream, dst.data(), false);
}

void SyncInferRequest::ensure_input_allocated(size_t input_idx) const {
    // Serializes lazy allocation against concurrent get_tensor()/infer().
    auto inputs = m_user_inputs.write();
    auto it = inputs->find(input_idx);
    if (it != inputs->end() && it->second.ptr) {
        return;  // already materialized
    }
    // const_cast: base set_tensor() is non-const.
    const_cast<SyncInferRequest&>(*this).allocate_input(input_idx, *inputs);
}

void SyncInferRequest::ensure_output_allocated(size_t output_idx) const {
    auto outputs = m_user_outputs.write();
    auto it = outputs->find(output_idx);
    if (it != outputs->end() && it->second.ptr) {
        return;  // already materialized or user-provided
    }
    // const_cast: base set_tensor() is non-const.
    auto& self = const_cast<SyncInferRequest&>(*this);
    const auto& port = m_output_ports_map.at(output_idx);
    (*outputs)[output_idx] = {self.create_host_tensor(port.get_partial_shape(), port.get_element_type()),
                             TensorOwner::PLUGIN};
    self.ov::ISyncInferRequest::set_tensor(port, outputs->at(output_idx).ptr);
    GPU_DEBUG_LOG << "[lazy alloc] output " << output_idx << " materialized" << std::endl;
}

void SyncInferRequest::allocate_input(size_t input_idx, GuardedMap::map_t& user_inputs) {
    // Caller passes the already write-locked map. Shape/type come from m_input_ports_map (this
    // compiled model's own port), not a caller port which may carry a different (un-reshaped) shape.
    const auto& internal_port = m_input_ports_map.at(input_idx);
    const auto& shape = internal_port.get_partial_shape();
    auto element_type = internal_port.get_element_type();

    user_inputs[input_idx] = {create_host_tensor(shape, element_type), TensorOwner::PLUGIN};
    if (element_type == ov::element::string) {
        // In case the element type is string and input data is an empty string,
        // it produces the segmentation fault unless the each element of tensor.data is initialized.
        auto* data = user_inputs.at(input_idx).ptr->data<std::string>();
        std::uninitialized_fill_n(data, user_inputs.at(input_idx).ptr->get_size(), std::string());
    }
    // Base-qualified to avoid re-entering the input lock; use internal_port to match the allocated shape.
    ov::ISyncInferRequest::set_tensor(internal_port, user_inputs.at(input_idx).ptr);
}

void SyncInferRequest::allocate_output(const ov::Output<const ov::Node>& port,
                                       size_t output_idx,
                                       GuardedMap::map_t& user_outputs) {
    const auto& shape = port.get_partial_shape();
    auto element_type = port.get_element_type();

    // EXPERIMENTAL (CVS-192347): defer static output host tensor. Reserve a null slot;
    // materialized lazily via ensure_output_allocated() or replaced by user set_tensor() (IOBinding).
    const bool can_defer = shape.is_static() && element_type != ov::element::string;
    if (can_defer) {
        user_outputs[output_idx] = {nullptr, TensorOwner::PLUGIN};
        GPU_DEBUG_LOG << "[lazy alloc] reserved output slot " << output_idx << " shape: " << shape << std::endl;
        return;
    }

    user_outputs[output_idx] = {create_host_tensor(shape, element_type), TensorOwner::PLUGIN};
    ov::ISyncInferRequest::set_tensor(port, user_outputs.at(output_idx).ptr);

    // For dynamic outputs with USM host support, create an OutputMemoryBlock
    // that will be plugged into the graph to enable zero-copy output.
    auto&& engine = m_graph->get_engine();
    const auto& device_info = engine.get_device_info();
    // In the case of dynamic shapes, the total_output_bytes is useless as the actual output size is determined only at runtime.
    // For dGPUs, using USM Host memory for outputs may lead to performance degradation in some scenarios (see can_use_usm_host impl).
    // We have to be conservative and enable USM Host memory for dynamic outputs only on iGPUs.
    if (cldnn::device_type::integrated_gpu == device_info.dev_type && shape.is_dynamic() && can_use_usm_host(engine, total_output_bytes)) {
        auto device_et = convert_to_supported_device_type(element_type);
        if (!is_convert_required(device_et, element_type)) {
            m_output_memory_blocks[output_idx] = std::make_unique<OutputMemoryBlock>(engine);
        }
    }
}

void SyncInferRequest::allocate_inputs() {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "SyncInferRequest::allocate_inputs");

    auto inputs = m_user_inputs.write();
    // Reserve up-front to avoid rehashing while the lazy path holds the lock.
    inputs->reserve(m_input_ports_map.size());
    m_input_upload_caches.reserve(m_input_ports_map.size());

    for (const auto& it : m_input_ports_map) {
        size_t input_idx = it.first;
        const auto& port = it.second;
        GPU_DEBUG_LOG << "[init input blob with index: " << input_idx << "]" << " shape: " << port.get_partial_shape() << " type: " << port.get_element_type()
                      << std::endl;

        bool is_nv12_input = false;
        if (port.get_rt_info().count(ov::preprocess::TensorInfoMemoryType::get_type_info_static()) != 0U) {
            std::string mem_type =
                port.get_rt_info().at(ov::preprocess::TensorInfoMemoryType::get_type_info_static()).as<ov::preprocess::TensorInfoMemoryType>().value;
            if (mem_type.find(ov::intel_gpu::memory_type::surface) != std::string::npos) {
                is_nv12_input = true;
            }
        }

        if (!is_nv12_input) {
            const auto& pshape = port.get_partial_shape();
            const bool can_defer = pshape.is_static() && port.get_element_type() != ov::element::string;
            if (can_defer) {
                // Reserve a null slot; materialized lazily or replaced by set_tensor().
                (*inputs)[input_idx] = {nullptr, TensorOwner::PLUGIN};
                GPU_DEBUG_LOG << "[lazy alloc] reserved input slot " << input_idx << " shape: " << pshape << std::endl;
            } else {
                // Dynamic/string inputs stay eager.
                allocate_input(input_idx, *inputs);
            }
        }
    }
}

void SyncInferRequest::allocate_outputs() {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "SyncInferRequest::allocate_outputs");

    total_output_bytes = 0;
    auto outputs = m_user_outputs.write();
    outputs->reserve(m_output_ports_map.size());
    // allocate outputs
    for (const auto& it : m_output_ports_map) {
        size_t output_idx = it.first;
        const auto& port = it.second;
        GPU_DEBUG_LOG << "[init output blob with index: " << output_idx << "]" << " shape: " << port.get_partial_shape() << " type: " << port.get_element_type()
                      << std::endl;

        allocate_output(port, output_idx, *outputs);
        const auto& pshape = port.get_partial_shape();
        // Deferred static outputs have no tensor yet; size them from the static shape.
        if (pshape.is_static()) {
            total_output_bytes += ov::util::get_memory_size(port.get_element_type(),
                                                            ov::shape_size(pshape.to_shape()));
        } else {
            total_output_bytes += ov::ISyncInferRequest::get_tensor(port)->get_byte_size();
        }
    }
}

void SyncInferRequest::allocate_states() {
    const auto& network = m_graph->get_network();
    const auto& variables_info = network->get_variables_info();
    for (const auto& vi : variables_info) {
        const auto& state_prims = vi.second.m_primitives;
        bool indirect_kv_cache = false;
        int64_t beam_axis = 0;
        int64_t concat_axis = 0;
        bool compressed = false;
        bool has_zp_state = false;
        auto kv_cache_shape = vi.second.m_layout.get_partial_shape();
        std::vector<cldnn::layout> states_layouts;
        for (const auto& p : state_prims) {
            if (const auto* kv_cache_prim = dynamic_cast<const cldnn::kv_cache*>(p)) {
                indirect_kv_cache = kv_cache_prim->indirect;
                beam_axis = ov::util::normalize(kv_cache_prim->gather_axis, kv_cache_shape.size());
                concat_axis = ov::util::normalize(kv_cache_prim->concat_axis, kv_cache_shape.size());
                compressed = kv_cache_prim->compressed;
                has_zp_state = kv_cache_prim->get_compression_zp_inputs_num() > 0;
                if (kv_cache_prim->requires_identity_beam_idx) {
                    OPENVINO_ASSERT(kv_cache_prim->indirect && kv_cache_prim->input.size() > cldnn::kv_cache::beam_idx_input,
                                    "[GPU] kv_cache '",
                                    kv_cache_prim->id,
                                    "' requires an identity beam_idx but has no beam_idx input");
                    m_identity_beam_idx_inputs.insert(kv_cache_prim->input[cldnn::kv_cache::beam_idx_input].pid);
                }
            } else if (const auto* read_value = dynamic_cast<const cldnn::read_value*>(p)) {
                states_layouts = read_value->output_layouts;
            }
        }

        if (compressed) {
            m_variables.emplace(vi.first,
                                std::make_shared<VariableStateIndirectKVCacheCompressed>(vi.second,
                                                                                         m_context,
                                                                                         m_shape_predictor,
                                                                                         states_layouts,
                                                                                         beam_axis,
                                                                                         concat_axis,
                                                                                         has_zp_state));
        } else if (indirect_kv_cache) {
            m_variables.emplace(vi.first, std::make_shared<VariableStateIndirectKVCache>(vi.second, m_context, m_shape_predictor, beam_axis, concat_axis));
        } else {
            m_variables.emplace(vi.first, std::make_shared<VariableState>(vi.second,
                                                                          m_context,
                                                                          m_shape_predictor,
                                                                          network->get_program()->get_tensor_conversion()));
        }
    }

    // The beam_idx checked by enqueue() must be a model input: IndirectSparseAttentionOpt and
    // QSAIndexerBlockCacheFusionMatcher only accept a Parameter, which is lowered to an input_layout of the same id.
    for (const auto& beam_idx : m_identity_beam_idx_inputs) {
        const bool is_input = std::any_of(m_input_ports_map.begin(), m_input_ports_map.end(), [&](const auto& it) {
            const auto names = m_graph->input_port_index_to_internal(it.first);
            return std::find(names.begin(), names.end(), beam_idx) != names.end();
        });
        OPENVINO_ASSERT(is_input,
                        "[GPU] '",
                        beam_idx,
                        "' is not a model input: beam search could not be rejected for the sparse attention KV caches it reorders.");
    }
}

void SyncInferRequest::prepare_state(const std::string& name, const std::shared_ptr<VariableStateBase>& variable) {
    m_graph->get_network()->set_variable(name, variable);
}

std::vector<cldnn::event::ptr> SyncInferRequest::prepare_batched_input(size_t input_idx,
                                                                       const ov::Output<const ov::Node>& port,
                                                                       const std::vector<ov::SoPtr<ov::ITensor>>& user_tensors) {
    std::vector<cldnn::event::ptr> ret_events;
    bool is_host = all_host_tensors(user_tensors);
    bool is_remote_buffer = all_remote_buffers(user_tensors);
    const cldnn::primitive::primitive_id_arr& internal_names = m_graph->input_port_index_to_internal(input_idx);
    // Host buffers are merged to single tensor
    if (is_host || is_remote_buffer) {
        auto tmp_shape = user_tensors.at(0)->get_shape();
        auto tmp_et = user_tensors.at(0)->get_element_type();
        tmp_shape[0] = user_tensors.size();
        std::shared_ptr<ov::ITensor> merged_tensor = nullptr;
        if (is_host) {
            merged_tensor = m_context->create_host_tensor(tmp_et, tmp_shape)._ptr;
            auto* ptr = static_cast<uint8_t*>(merged_tensor->data());
            ov::parallel_for(user_tensors.size(), [&](size_t i) {
                const auto& tensor = user_tensors.at(i);
                std::memcpy(ptr + i * tensor->get_byte_size(), tensor->data(), tensor->get_byte_size());
            });
        } else {
            const auto& stream = m_graph->get_network()->get_stream();
            merged_tensor = m_context->create_tensor(tmp_et, tmp_shape, {})._ptr;
            auto merged_memory = std::dynamic_pointer_cast<RemoteTensorImpl>(merged_tensor)->get_memory();
            cldnn::mem_lock<uint8_t> dst_lock(merged_memory, stream);
            for (size_t i = 0; i < user_tensors.size(); i++) {
                auto input_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(user_tensors[i]._ptr);
                cldnn::mem_lock<uint8_t> src_lock(input_tensor->get_memory(), stream);
                std::memcpy(dst_lock.data() + i * input_tensor->get_byte_size(), src_lock.data(), input_tensor->get_byte_size());
            }
        }

        if (m_identity_beam_idx_inputs.count(internal_names[0]) != 0) {
            check_identity_beam_idx(merged_tensor, internal_names[0]);
        }
        auto events = prepare_input(internal_names[0], input_idx, port, {merged_tensor, TensorOwner::PLUGIN});
        std::move(events.begin(), events.end(), std::back_inserter(ret_events));
    } else {
        OPENVINO_ASSERT(user_tensors.size() == internal_names.size(), "[GPU] Internal names and user tensors size mismatch");
        for (size_t i = 0; i < user_tensors.size(); i++) {
            auto events = prepare_input(internal_names[i], input_idx, port, {user_tensors[i]._ptr, TensorOwner::USER});
            std::move(events.begin(), events.end(), std::back_inserter(ret_events));
        }
    }

    return ret_events;
}

std::vector<cldnn::event::ptr> SyncInferRequest::prepare_input(const std::string& internal_name,
                                                               size_t input_idx,
                                                               const ov::Output<const ov::Node>& port,
                                                               const TensorWrapper& user_tensor_wrapper,
                                                               bool is_temporary_repacked_input) {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, openvino::itt::handle("SyncInferRequest::prepare_input: " + internal_name));
    OPENVINO_ASSERT(is_contiguous_or_remote(user_tensor_wrapper.ptr),
                    "[GPU] Non-contiguous host input tensor must be repacked before prepare_input: ",
                    internal_name);

    auto pshape = port.get_partial_shape();
    auto is_dynamic = pshape.is_dynamic();
    auto user_tensor = user_tensor_wrapper.ptr;
    auto element_type = user_tensor->get_element_type();

    auto remote_tensor_impl_ptr = std::dynamic_pointer_cast<RemoteTensorImpl>(user_tensor);
    auto iremote_tensor_ptr = std::dynamic_pointer_cast<IRemoteTensor>(user_tensor);
    auto usm_host_ptr = std::dynamic_pointer_cast<USMHostTensor>(user_tensor);
    bool is_generic_remote = iremote_tensor_ptr != nullptr && remote_tensor_impl_ptr == nullptr;
    bool is_remote_tensor_impl = remote_tensor_impl_ptr != nullptr;
    bool is_usm_host_tensor = usm_host_ptr != nullptr && usm_host_ptr->get_impl()->get_context() == m_context;

    GPU_DEBUG_TRACE_DETAIL << "Prepare input for " << internal_name << " (is_remote_tensor_impl ? " << is_remote_tensor_impl << ", is_usm_host_tensor ? "
                           << is_usm_host_tensor << ", is_generic_remote ? " << is_generic_remote << ")" << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "    port shape       : " << pshape.to_string() << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "    user_tensor shape: " << user_tensor->get_shape().to_string() << std::endl;

    auto network = m_graph->get_network();
    auto& engine = m_graph->get_engine();
    auto& stream = network->get_stream();

    auto need_lockable_mem = network->does_node_need_lockable_output(internal_name);

    OPENVINO_ASSERT(pshape.compatible(ov::PartialShape(user_tensor->get_shape())) || is_batched_input(port),
                    "[GPU] The input tensor size is not equal to model port shape, can't handle input tensor with name: ",
                    internal_name,
                    ", because model input (shape=",
                    pshape,
                    ") and tensor (shape=",
                    user_tensor->get_shape(),
                    ") are incompatible");

    auto device_tensor_et = convert_to_supported_device_type(element_type);
    bool convert_needed = is_convert_required(element_type, device_tensor_et);
    auto& upload_cache = m_input_upload_caches[input_idx];
    if (!upload_cache.readonly_checked || upload_cache.internal_name != internal_name) {
        upload_cache.internal_name = internal_name;
        upload_cache.verified_readonly_input = is_verified_readonly_input_node(*network, internal_name);
        upload_cache.readonly_checked = true;
    }

    if (is_remote_tensor_impl) {
        upload_cache.dst_buffer_ptr = nullptr;
        if (convert_needed) {
            m_plugin_inputs[input_idx] = {create_device_tensor(pshape, ::data_type_for_remote_tensor(element_type), false), TensorOwner::PLUGIN};
        } else {
            m_plugin_inputs[input_idx] = user_tensor_wrapper;
        }
    } else if (is_usm_host_tensor && !convert_needed) {
        upload_cache.dst_buffer_ptr = nullptr;
        if (element_type != ::data_type_for_remote_tensor(element_type)) {
            m_plugin_inputs[input_idx] = {std::make_shared<RemoteTensorImpl>(m_context,
                                                                             user_tensor->get_shape(),
                                                                             ::data_type_for_remote_tensor(element_type),
                                                                             TensorType::BT_USM_SHARED,
                                                                             user_tensor->data()),
                                          TensorOwner::USER};
        } else {
            m_plugin_inputs[input_idx] = {usm_host_ptr->get_impl(), user_tensor_wrapper.owner};
        }
        is_remote_tensor_impl = true;
    }

    auto user_tensor_mem_type = cldnn::allocation_type::unknown;
    if (!is_remote_tensor_impl && !is_generic_remote) {
        if (is_usm_host_tensor) {
            user_tensor_mem_type = cldnn::allocation_type::usm_host;
        } else {
            const void* host_ptr = user_tensor->data();
            if (!is_temporary_repacked_input && host_ptr != nullptr) {
                if (upload_cache.last_queried_tensor == user_tensor.get() && upload_cache.last_queried_host_ptr == host_ptr) {
                    user_tensor_mem_type = upload_cache.cached_usm_type;
                } else {
                    user_tensor_mem_type = engine.detect_usm_allocation_type(host_ptr);
                    upload_cache.last_queried_tensor = user_tensor.get();
                    upload_cache.last_queried_host_ptr = host_ptr;
                    upload_cache.cached_usm_type = user_tensor_mem_type;
                }
            } else if (host_ptr != nullptr) {
                user_tensor_mem_type = engine.detect_usm_allocation_type(host_ptr);
            }
        }
    }

    auto plugin_tensor_mem_type = cldnn::allocation_type::unknown;
    if (m_plugin_inputs.count(input_idx)) {
        plugin_tensor_mem_type = std::dynamic_pointer_cast<RemoteTensorImpl>(m_plugin_inputs[input_idx].ptr)->get_original_memory()->get_allocation_type();
    }

    // Note: currently, using USM Host memory for dGPUs in some scenarios (LLMs) leads to performance degradation,
    // so apply wider USM Host memory type detection only for iGPUs
    auto usm_host_raw_ptr = engine.get_device_info().dev_type == cldnn::device_type::integrated_gpu && user_tensor_mem_type == cldnn::allocation_type::usm_host;

    bool update_device_tensor = ((m_plugin_inputs.count(input_idx) == 0) || (m_plugin_inputs[input_idx].owner == TensorOwner::USER && !is_remote_tensor_impl) ||
                                 (plugin_tensor_mem_type != cldnn::allocation_type::usm_host && usm_host_raw_ptr));
    if (update_device_tensor) {
        upload_cache.dst_buffer_ptr = nullptr;
        // If device input hasn't been created, then try to use user memory if it's usm_host, or allocate new device buffer
        m_plugin_inputs[input_idx] =
            create_or_share_device_tensor(user_tensor_wrapper, internal_name, pshape, device_tensor_et, convert_needed || need_lockable_mem);
    } else if (!is_remote_tensor_impl) {
        // Device memory has been created on previous iterations. Try to reuse whenever it's possible
        auto device_tensor_wrapper = m_plugin_inputs.at(input_idx);
        auto device_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(device_tensor_wrapper.ptr);
        if (is_dynamic) {
            if (device_tensor->get_original_memory()->size() < user_tensor->get_byte_size()) {
                upload_cache.dst_buffer_ptr = nullptr;
                auto actual_shape =
                    predict_shape(internal_name,
                                  cldnn::layout(user_tensor->get_shape(), element_type, cldnn::format::get_default_format(user_tensor->get_shape().size())),
                                  *m_shape_predictor);
                GPU_DEBUG_TRACE_DETAIL << "    actual memory shape: " << actual_shape.to_string() << std::endl;
                auto new_tensor = create_device_tensor(actual_shape, device_tensor_et, need_lockable_mem);
                new_tensor->set_shape(user_tensor->get_shape());
                m_plugin_inputs[input_idx] = {new_tensor, TensorOwner::PLUGIN};
            }
        }
    }

    auto device_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(m_plugin_inputs.at(input_idx).ptr);
    if (is_dynamic) {
        OPENVINO_ASSERT(device_tensor->get_original_memory()->size() >= user_tensor->get_size(),
                        "[GPU] Size of input device tensor (=",
                        device_tensor->get_original_memory()->size(),
                        ") is expected to be greater or equal to user tensor (=",
                        user_tensor->get_size(),
                        ") in dynamic case for ",
                        internal_name);
        // tensor reshape below is expected to work w/o reallocation
        device_tensor->set_shape(user_tensor->get_shape());
    } else {
        OPENVINO_ASSERT(device_tensor->get_size() == user_tensor->get_size(),
                        "[GPU] Size of user tensor (=",
                        user_tensor->get_size(),
                        ") and device tensor (=",
                        device_tensor->get_size(),
                        ") don't match for ",
                        internal_name,
                        ". Those are expected to be equal in case of static shape of the port");
    }

    auto memory = device_tensor->get_memory();
    // WA to extend shape to ranks expected by legacy shape infer. Remove after full migration to new shape infer
    if (!m_graph->get_config().get_allow_new_shape_infer()) {
        auto new_layout = memory->get_layout();
        new_layout.set_partial_shape(m_graph->get_input_layouts().at(input_idx).get_shape());
        memory = engine.reinterpret_buffer(*memory, new_layout);
    }

    cldnn::event::ptr ret_event = nullptr;
    if (convert_needed) {
        upload_cache.dst_buffer_ptr = nullptr;
        if (is_remote_tensor_impl) {
            convert_and_copy(remote_tensor_impl_ptr->get_memory(), device_tensor->get_memory(), stream);
        } else {
            convert_and_copy(user_tensor.get(), device_tensor.get(), stream);
        }
    } else {
        if (!is_remote_tensor_impl && !is_generic_remote) {
            const auto* src_ptr = static_cast<const uint8_t*>(user_tensor->data());
            if (!same_host_mem(memory, src_ptr)) {
                const size_t byte_size = user_tensor->get_byte_size();
                const void* dst_ptr = memory->buffer_ptr();
                const bool can_dedup_upload = upload_cache.verified_readonly_input &&
                                              (element_type == ov::element::i32 || element_type == ov::element::i64) &&
                                              !need_lockable_mem &&
                                              !is_temporary_repacked_input &&
                                              !update_device_tensor &&
                                              !is_batched_input(port) &&
                                              m_plugin_inputs.at(input_idx).owner == TensorOwner::PLUGIN &&
                                              dst_ptr != nullptr &&
                                              src_ptr != nullptr &&
                                              byte_size > 0 &&
                                              byte_size <= 256;
                if (can_dedup_upload) {
                    const auto& cur_shape = user_tensor->get_shape();
                    if (upload_cache.dst_buffer_ptr == dst_ptr &&
                        upload_cache.last_shape == cur_shape &&
                        upload_cache.last_bytes.size() == byte_size &&
                        std::memcmp(upload_cache.last_bytes.data(), src_ptr, byte_size) == 0) {
                        // Device buffer already holds identical metadata bytes; skip redundant HtoD DMA.
                    } else {
                        upload_cache.dst_buffer_ptr = dst_ptr;
                        upload_cache.last_shape = cur_shape;
                        upload_cache.last_bytes.assign(src_ptr, src_ptr + byte_size);
                        ret_event = memory->copy_from(stream, src_ptr, false);
                    }
                } else {
                    upload_cache.dst_buffer_ptr = nullptr;
                    // WA: Set need_lockable_mem as a blocking argument
                    // The current input_layout (wait_for_events) does not provide proper synchronization for subsequent CPU implementations
                    // For IOQ, it creates an already set user event, leading to accessing memory that hasn't completed copying
                    // For OOOQ, it enqueues a barrier that is ignored by the memory_lock functions, also causing access to not ready memory
                    // temporary repacked input from enqueue() is freed afterwards, so the upload needs to finish first
                    ret_event = memory->copy_from(stream, src_ptr, need_lockable_mem || is_temporary_repacked_input);
                }
            } else {
                upload_cache.dst_buffer_ptr = nullptr;
            }
        } else if (is_generic_remote) {
            upload_cache.dst_buffer_ptr = nullptr;
            user_tensor->copy_to(device_tensor);
        } else {
            upload_cache.dst_buffer_ptr = nullptr;
        }
    }

    GPU_DEBUG_TRACE_DETAIL << internal_name << " with index " << input_idx << " prepare input: " << memory->buffer_ptr()
                           << " alloc_type: " << memory->get_allocation_type() << std::endl;
    network->set_input_data(internal_name, memory);

    if (ret_event && !ret_event->is_set()) {
        return {ret_event};
    }
    return {};
}

std::vector<cldnn::event::ptr> SyncInferRequest::prepare_output(size_t output_idx,
                                                                const ov::Output<const ov::Node>& port,
                                                                const TensorWrapper& user_tensor_wrapper) {
    OV_ITT_SCOPED_TASK(itt::domains::intel_gpu_plugin, "SyncInferRequest::prepare_output");
    auto pshape = port.get_partial_shape();
    auto is_dynamic = pshape.is_dynamic();
    auto element_type = port.get_element_type();
    auto user_tensor = user_tensor_wrapper.ptr;
    auto iremote_tensor_ptr = std::dynamic_pointer_cast<IRemoteTensor>(user_tensor);
    auto remote_tensor_impl_ptr = std::dynamic_pointer_cast<RemoteTensorImpl>(user_tensor);
    auto internal_name = m_output_names_map.at(output_idx);
    bool is_remote_tensor_impl = remote_tensor_impl_ptr != nullptr;
    bool is_generic_remote = iremote_tensor_ptr != nullptr && remote_tensor_impl_ptr == nullptr;

    GPU_DEBUG_TRACE_DETAIL << "Prepare output for " << internal_name << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "    port shape       : " << pshape.to_string() << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "    user_tensor shape: " << user_tensor->get_shape().to_string() << std::endl;

    if (user_tensor->get_size() > 0) {
        OPENVINO_ASSERT(pshape.compatible(ov::PartialShape(user_tensor->get_shape())),
                        "[GPU] The output tensor size is not equal to model port shape, can't handle output tensor with name: ",
                        internal_name,
                        ", because model output (shape=",
                        pshape,
                        ") and tensor (shape=",
                        user_tensor->get_shape(),
                        ") are incompatible");
    }

    auto network = m_graph->get_network();
    auto device_tensor_et = convert_to_supported_device_type(element_type);
    bool convert_needed = is_convert_required(device_tensor_et, element_type);

    if (is_remote_tensor_impl && !convert_needed) {
        // Even if the network is dynamic, if user tensor's shape is static, remote tensor can be set as plugin's output tensor
        m_plugin_outputs[output_idx] = user_tensor_wrapper;
    }

    if (!is_dynamic) {
        bool need_lockable_mem = network->does_node_need_lockable_output(internal_name);
        bool has_device_buffer = m_plugin_outputs.count(output_idx) > 0;
        bool update_device_tensor =
            !has_device_buffer || is_generic_remote ||
            (m_plugin_outputs[output_idx].owner == TensorOwner::USER && !is_remote_tensor_impl);
        if (update_device_tensor) {
            if (!is_remote_tensor_impl) {
                m_plugin_outputs[output_idx] =
                    create_or_share_device_tensor(user_tensor_wrapper, internal_name, pshape, device_tensor_et, need_lockable_mem || convert_needed);
            } else {
                m_plugin_outputs[output_idx] = {create_device_tensor(pshape, device_tensor_et, need_lockable_mem || convert_needed), TensorOwner::PLUGIN};
            }
        }
    } else if (is_generic_remote) {
        // A generic remote output cannot reuse a previous dynamic binding.
        m_plugin_outputs.erase(output_idx);
    }

    if (is_dynamic && user_tensor_wrapper.owner == TensorOwner::USER) {
        // Caller-owned memory and the plugin-owned OutputMemoryBlock are mutually exclusive.
        network->unregister_output_memory_block(internal_name);

        if (!is_remote_tensor_impl && !is_generic_remote) {
            const bool had_caller_owned_output_buffer =
                m_plugin_outputs.count(output_idx) > 0 && m_plugin_outputs[output_idx].owner == TensorOwner::USER;
            auto& engine = m_graph->get_engine();
            // Caller output memory is only bound directly on iGPU; elsewhere the graph never writes into it.
            const bool is_igpu = engine.get_device_info().dev_type == cldnn::device_type::integrated_gpu;
            const bool overlap_unsupported = is_igpu && !can_use_caller_output_memory(user_tensor, user_tensor_wrapper.actual_size);
            // Import a caller USM-host pointer as a shared remote tensor so the graph writes into it directly.
            // Non-contiguous views stay on the copy path, so stride handling lives in one place.
            const bool can_share_user_usm_host =
                is_igpu && !convert_needed && !overlap_unsupported && user_tensor->is_continuous() &&
                engine.detect_usm_allocation_type(user_tensor->data()) == cldnn::allocation_type::usm_host &&
                can_use_usm_host(engine, total_output_bytes);
            const bool need_lockable_mem = network->does_node_need_lockable_output(internal_name);
            auto create_plugin_output = [&]() -> TensorWrapper {
                auto tensor_shape = user_tensor->get_shape();
                auto actual_memory_shape = predict_shape(internal_name,
                                                         cldnn::layout(tensor_shape,
                                                                       device_tensor_et,
                                                                       cldnn::format::get_default_format(tensor_shape.size())),
                                                         *m_shape_predictor);
                // Check if an existing plugin output can be reused, otherwise create a new one.
                auto existing = m_plugin_outputs.find(output_idx);
                if (existing != m_plugin_outputs.end() && existing->second.owner == TensorOwner::PLUGIN) {
                    auto existing_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(existing->second.ptr);
                    auto required_layout = cldnn::layout(actual_memory_shape,
                                                         device_tensor_et,
                                                         cldnn::format::get_default_format(actual_memory_shape.size()));
                    if (existing_tensor && existing_tensor->get_element_type() == device_tensor_et &&
                        existing_tensor->get_original_memory()->get_layout().format == required_layout.format &&
                        existing_tensor->get_original_memory()->count() >= ov::shape_size(actual_memory_shape) &&
                        existing_tensor->get_original_memory()->size() >= required_layout.bytes_count() &&
                        ((!need_lockable_mem && !convert_needed) ||
                         existing_tensor->get_original_memory()->get_allocation_type() != cldnn::allocation_type::usm_device)) {
                        existing_tensor->set_shape(actual_memory_shape);
                        return existing->second;
                    }
                }
                return {create_device_tensor(actual_memory_shape, device_tensor_et, need_lockable_mem || convert_needed), TensorOwner::PLUGIN};
            };
            if (can_share_user_usm_host) {
                // Bind the caller's full recorded capacity: wait() may have shrunk the tensor's logical shape.
                const ov::Shape capacity_shape{user_tensor_wrapper.actual_size * 8 / device_tensor_et.bitwidth()};
                TensorWrapper candidate{std::make_shared<RemoteTensorImpl>(m_context,
                                                                           capacity_shape,
                                                                           ::data_type_for_remote_tensor(device_tensor_et),
                                                                           TensorType::BT_USM_SHARED,
                                                                           user_tensor->data()),
                                        TensorOwner::USER};
                auto candidate_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(candidate.ptr);
                if (candidate_tensor && candidate_tensor->get_memory() && candidate_tensor->get_memory()->size() != 0 &&
                    may_bind_caller_output(internal_name, user_tensor->data())) {
                    m_plugin_outputs[output_idx] = std::move(candidate);
                } else {
                    m_plugin_outputs[output_idx] = create_plugin_output();
                }
            } else if (overlap_unsupported || had_caller_owned_output_buffer) {
                // Unsafe input overlap, or a stale caller binding to drop: use plugin-owned memory, copied out in wait().
                m_plugin_outputs[output_idx] = create_plugin_output();
            }
        }
    }

    // Missing output in _plugin_outputs means that the network is dynamic and outputs couldn't be pre-allocated
    if (m_plugin_outputs.find(output_idx) == m_plugin_outputs.end()) {
        // Requests on one stream share the network: drop a caller buffer bound by another request.
        if (is_dynamic) {
             network->release_user_output_memory(internal_name);
        }
        // For dynamic PLUGIN-owned outputs with an OutputMemoryBlock, register the block
        // into the network so that realloc_outputs() can use it for zero-copy output.
        if (is_dynamic && user_tensor_wrapper.owner == TensorOwner::PLUGIN) {
            auto block_it = m_output_memory_blocks.find(output_idx);
            if (block_it != m_output_memory_blocks.end()) {
                network->register_output_memory_block(internal_name, block_it->second.get());
            }
        }
        return {};
    }

    auto output_tensor = std::dynamic_pointer_cast<RemoteTensorImpl>(m_plugin_outputs.at(output_idx).ptr);
    // A dynamic output binds the full allocation: its logical shape follows each run, writers reinterpret it anyway.
    auto output_memory = is_dynamic ? output_tensor->get_original_memory() : output_tensor->get_memory();
    GPU_DEBUG_TRACE_DETAIL << internal_name << " with index " << output_idx << " prepare output: " << output_memory->buffer_ptr() << std::endl;
    return network->set_output_memory(internal_name, output_memory, is_dynamic && (is_remote_tensor_impl || user_tensor));
}

void SyncInferRequest::init_mappings() {
    const auto& inputs = get_inputs();
    for (size_t input_idx = 0; input_idx < inputs.size(); ++input_idx) {
        m_input_ports_map[input_idx] = inputs[input_idx];
    }

    const auto& outputs = get_outputs();
    for (size_t output_idx = 0; output_idx < outputs.size(); ++output_idx) {
        m_output_ports_map[output_idx] = outputs[output_idx];
        m_output_names_map[output_idx] = m_graph->out_port_index_to_internal(output_idx);
    }
}

bool SyncInferRequest::is_batched_input(const ov::Output<const ov::Node>& port) const {
    return m_batched_tensors.count(port.get_tensor_ptr()) > 0;
}

bool SyncInferRequest::can_use_caller_output_memory(const std::shared_ptr<ov::ITensor>& output_tensor,
                                                    size_t output_capacity_bytes) {
    const auto [output_ptr, output_logical_size] = tensor_alias_range(output_tensor);
    if (output_ptr == nullptr) {
        return true;
    }
    // wait() can shrink the output tensor's logical shape while the caller keeps the larger allocation,
    // so use the recorded capacity: a later growth would write the full span and could hit an input in the tail.
    const size_t output_size = std::max(output_logical_size, output_capacity_bytes);

    if (!m_input_alias_ranges_valid) {
        m_input_alias_ranges.clear();
        auto inputs = m_user_inputs.read();
        for (const auto& entry : *inputs) {
            const auto& wrapper = entry.second;
            const auto [input_ptr, input_logical_size] = tensor_alias_range(wrapper.ptr);
            if (input_ptr == nullptr) {
                continue;
            }
            // Like the output span, use recorded capacity to catch outputs starting in an input's unused tail.
            m_input_alias_ranges.push_back({input_ptr, std::max(input_logical_size, wrapper.actual_size), entry.first});
        }
        m_input_alias_ranges_valid = true;
    }

    size_t overlapping_inputs = 0;
    for (const auto& input : m_input_alias_ranges) {
        if (!byte_ranges_overlap(output_ptr, output_size, input.ptr, input.size)) {
            continue;
        }
        // A partial/offset overlap is never safe; an exact-address overlap is left to may_bind_caller_output().
        if (input.ptr != output_ptr) {
            return false;
        }
        if (++overlapping_inputs > 1) {
            return false;
        }
    }
    return true;
}

bool SyncInferRequest::may_bind_caller_output(const std::string& output_id, const void* output_ptr) const {
    for (const auto& input : m_input_alias_ranges) {
        if (input.ptr != output_ptr) {
            continue;
        }
        // An input copied into plugin memory isn't the graph's buffer, so the output can't clobber it.
        const auto plugin_input = m_plugin_inputs.find(input.port_idx);
        if (plugin_input != m_plugin_inputs.end() && tensor_alias_range(plugin_input->second.ptr).first != output_ptr) {
            continue;
        }
        return m_graph->get_network()->may_alias(output_id, m_graph->input_port_index_to_internal(input.port_idx)[0]);
    }
    return true;
}

}  // namespace ov::intel_gpu

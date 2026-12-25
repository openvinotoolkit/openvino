// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "failsafe.hpp"

#include <cstring>
#include <exception>
#include <utility>

#include "openvino/runtime/make_tensor.hpp"

namespace {

[[noreturn]] void throw_failsafe_error(const char* stage, const std::exception_ptr& failure) {
    try {
        if (failure) {
            std::rethrow_exception(failure);
        }
    } catch (const std::exception& ex) {
        OPENVINO_THROW("Failsafe ", stage, " fallback exhausted: ", ex.what());
    } catch (...) {
        OPENVINO_THROW("Failsafe ", stage, " fallback exhausted");
    }

    OPENVINO_THROW("Failsafe ", stage, " fallback exhausted");
}

}  // namespace

ov::SoPtr<ov::ICompiledModel> ov::npuw::failsafe::CompiledModel::create(
    const std::shared_ptr<ov::Model>& model,
    const std::shared_ptr<const ov::IPlugin>& plugin,
    const std::vector<std::string>& devices,
    const Factory& factory) {
    OPENVINO_ASSERT(!devices.empty(), "Failsafe compiled model requires at least one device");
    OPENVINO_ASSERT(static_cast<bool>(factory), "Failsafe compiled model requires a factory");

    // Wraps a single device too: NPUW binds the shared weights to the requests as WeightSharingTensorView, and the
    // failsafe request selects the tensor for its device (see InferRequest::set_tensor())
    auto compiled_model = std::make_shared<CompiledModel>(model, plugin, devices, factory);
    std::lock_guard<std::mutex> lock(compiled_model->m_mutex);
    compiled_model->ensure_active_compiled_model_locked();
    return {compiled_model, {}};
}

ov::npuw::failsafe::CompiledModel::CompiledModel(const std::shared_ptr<ov::Model>& model,
                                                 const std::shared_ptr<const ov::IPlugin>& plugin,
                                                 const std::vector<std::string>& devices,
                                                 const Factory& factory)
    : ov::ICompiledModel(model, plugin),
      m_devices(devices),
      m_factory(factory) {
    OPENVINO_ASSERT(!m_devices.empty(), "Failsafe compiled model requires at least one device");
    OPENVINO_ASSERT(static_cast<bool>(m_factory), "Failsafe compiled model requires a factory");
}

ov::npuw::failsafe::CompiledModel::ActiveState ov::npuw::failsafe::CompiledModel::ensure_active_compiled_model_locked()
    const {
    if (m_active_state.has_value()) {
        return m_active_state.value();
    }

    std::exception_ptr last_failure;
    for (std::size_t idx = 0; idx < m_devices.size(); ++idx) {
        try {
            auto compiled_model = m_factory(m_devices[idx]);
            OPENVINO_ASSERT(compiled_model._ptr != nullptr,
                            "Failsafe factory returned null compiled model for device ",
                            m_devices[idx]);
            m_active_state = ActiveState{idx, 0u, std::move(compiled_model)};
            return m_active_state.value();
        } catch (...) {
            last_failure = std::current_exception();
        }
    }

    throw_failsafe_error("compile", last_failure);
}

ov::npuw::failsafe::CompiledModel::ActiveState ov::npuw::failsafe::CompiledModel::failover_from_locked(
    std::size_t generation,
    const char* stage,
    std::exception_ptr failure) const {
    auto current = ensure_active_compiled_model_locked();
    if (current.generation != generation) {
        return current;
    }

    for (std::size_t idx = current.device_index + 1; idx < m_devices.size(); ++idx) {
        try {
            auto compiled_model = m_factory(m_devices[idx]);
            OPENVINO_ASSERT(compiled_model._ptr != nullptr,
                            "Failsafe factory returned null compiled model for device ",
                            m_devices[idx]);
            m_active_state = ActiveState{idx, current.generation + 1u, std::move(compiled_model)};
            return m_active_state.value();
        } catch (...) {
            failure = std::current_exception();
        }
    }

    throw_failsafe_error(stage, failure);
}

std::shared_ptr<ov::IAsyncInferRequest> ov::npuw::failsafe::CompiledModel::create_request(
    std::size_t& generation) const {
    std::lock_guard<std::mutex> lock(m_mutex);

    while (true) {
        const auto current = ensure_active_compiled_model_locked();
        try {
            auto request = current.compiled_model->create_infer_request();
            OPENVINO_ASSERT(request != nullptr,
                            "Failsafe compiled model returned null infer request for device ",
                            m_devices[current.device_index]);
            generation = current.generation;
            return request;
        } catch (...) {
            failover_from_locked(current.generation, "infer-request creation", std::current_exception());
        }
    }
}

bool ov::npuw::failsafe::CompiledModel::is_generation_current(std::size_t generation) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return ensure_active_compiled_model_locked().generation == generation;
}

std::size_t ov::npuw::failsafe::CompiledModel::active_device_index() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return ensure_active_compiled_model_locked().device_index;
}

std::string ov::npuw::failsafe::CompiledModel::active_device_name() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto current = ensure_active_compiled_model_locked();
    return m_devices[current.device_index];
}

bool ov::npuw::failsafe::CompiledModel::is_at_last_device() const {
    return active_device_index() + 1 == m_devices.size();
}

void ov::npuw::failsafe::CompiledModel::export_model(std::ostream& model) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_active_compiled_model_locked().compiled_model->export_model(model);
}

std::shared_ptr<const ov::Model> ov::npuw::failsafe::CompiledModel::get_runtime_model() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return ensure_active_compiled_model_locked().compiled_model->get_runtime_model();
}

void ov::npuw::failsafe::CompiledModel::set_property(const ov::AnyMap& properties) {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_active_compiled_model_locked().compiled_model->set_property(properties);
}

ov::Any ov::npuw::failsafe::CompiledModel::get_property(const std::string& name) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return ensure_active_compiled_model_locked().compiled_model->get_property(name);
}

std::shared_ptr<ov::ISyncInferRequest> ov::npuw::failsafe::CompiledModel::create_sync_infer_request() const {
    auto self = std::static_pointer_cast<const CompiledModel>(shared_from_this());
    auto request = std::make_shared<InferRequest>(std::move(self));
    request->ensure_inner_request_locked();
    return request;
}

std::shared_ptr<ov::IAsyncInferRequest> ov::npuw::failsafe::CompiledModel::create_infer_request() const {
    return std::make_shared<ov::IAsyncInferRequest>(create_sync_infer_request(),
                                                    get_task_executor(),
                                                    get_callback_executor());
}

ov::npuw::failsafe::InferRequest::InferRequest(std::shared_ptr<const CompiledModel> compiled_model)
    : ov::ISyncInferRequest(compiled_model),
      m_failsafe_compiled_model(std::move(compiled_model)) {}

void ov::npuw::failsafe::InferRequest::ensure_inner_request_locked() const {
    if (m_request != nullptr && m_failsafe_compiled_model->is_generation_current(m_generation)) {
        return;
    }

    m_request = m_failsafe_compiled_model->create_request(m_generation);
}

ov::npuw::failsafe::InferRequest::PortKey ov::npuw::failsafe::InferRequest::port_key_locked(
    const ov::Output<const ov::Node>& port) const {
    auto found = find_port(port);
    OPENVINO_ASSERT(found.found(), "Cannot find failsafe port ", port);
    return PortKey{port.get_node(), port.get_index(), found.is_output()};
}

bool ov::npuw::failsafe::InferRequest::is_output_port_locked(const ov::Output<const ov::Node>& port) const {
    return port_key_locked(port).is_output;
}

void ov::npuw::failsafe::InferRequest::infer() {
    std::lock_guard<std::mutex> lock(m_mutex);

    using Binding = std::pair<ov::Output<const ov::Node>, ov::SoPtr<ov::ITensor>>;
    std::vector<Binding> input_tensors;
    std::vector<Binding> output_tensors;
    bool need_rebind = false;

    ensure_inner_request_locked();
    for (auto&& port : m_failsafe_compiled_model->inputs()) {
        input_tensors.push_back(Binding{port, get_tensor_locked(port)});
    }
    for (auto&& port : m_failsafe_compiled_model->outputs()) {
        output_tensors.push_back(Binding{port, m_request->get_tensor(inner_port_locked(port))});
    }

    while (true) {
        ensure_inner_request_locked();
        try {
            if (need_rebind) {
                // A shared weight is bound again as the tensor for the new device: its view, not the remote tensor
                for (auto&& binding : input_tensors) {
                    set_inner_tensor_locked(binding.first, binding.second);
                }
                for (auto&& binding : output_tensors) {
                    m_request->set_tensor(inner_port_locked(binding.first), binding.second);
                }
            }
            // Run the device request with start_async() + wait(), not with infer().
            // Some device requests refuse infer(): an NPU model compiled with NPU_RUN_INFERENCES_SEQUENTIALLY (NPUW
            // turns it on for NPUW_UNFOLD_IREQS) runs only through start_async(). Since every NPUW submodel is wrapped
            // here, a single NPU device included, infer() failed with "Only start async is supported when
            // RUN_INFERENCES_SEQUENTIALLY is enabled!", and with a second device it silently fell back to it.
            // start_async() + wait() works for every request, and wait() still throws the device error, so the
            // fallback below keeps working.
            m_request->start_async();
            m_request->wait();
            need_rebind = false;
            return;
        } catch (...) {
            {
                std::lock_guard<std::mutex> model_lock(m_failsafe_compiled_model->m_mutex);
                m_failsafe_compiled_model->failover_from_locked(m_generation, "infer", std::current_exception());
            }
            m_request.reset();
            m_generation = std::numeric_limits<std::size_t>::max();
            need_rebind = true;
        }
    }
}

ov::Output<const ov::Node> ov::npuw::failsafe::InferRequest::inner_port_locked(
    const ov::Output<const ov::Node>& port) const {
    // The inner request may resolve its own ports only (e.g. a compiled model imported from a cache rebuilds its
    // I/O nodes): give it its port at the same index
    auto found = find_port(port);
    OPENVINO_ASSERT(found.found(), "Cannot find failsafe port ", port);
    const auto& inner_model = m_request->get_compiled_model();
    return found.is_input() ? inner_model->inputs().at(found.idx) : inner_model->outputs().at(found.idx);
}

void ov::npuw::failsafe::InferRequest::set_inner_tensor_locked(const ov::Output<const ov::Node>& port,
                                                               const ov::SoPtr<ov::ITensor>& tensor) const {
    if (ov::npuw::weights::has_device_tensor(tensor)) {
        m_request->set_tensor(
            inner_port_locked(port),
            ov::npuw::weights::select_tensor_for_device(tensor, m_failsafe_compiled_model->active_device_name()));
        return;
    }
    m_request->set_tensor(inner_port_locked(port), tensor);
}

ov::SoPtr<ov::ITensor> ov::npuw::failsafe::InferRequest::get_tensor_locked(
    const ov::Output<const ov::Node>& port) const {
    if (!m_weight_sharing_views.empty()) {
        const auto it = m_weight_sharing_views.find(port_key_locked(port));
        if (it != m_weight_sharing_views.end()) {
            return it->second;
        }
    }
    return m_request->get_tensor(inner_port_locked(port));
}

ov::SoPtr<ov::ITensor> ov::npuw::failsafe::InferRequest::get_tensor(const ov::Output<const ov::Node>& port) const {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_inner_request_locked();
    return get_tensor_locked(port);
}

void ov::npuw::failsafe::InferRequest::set_tensor(const ov::Output<const ov::Node>& port,
                                                  const ov::SoPtr<ov::ITensor>& tensor) {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_inner_request_locked();
    if (ov::npuw::weights::has_device_tensor(tensor)) {
        m_weight_sharing_views[port_key_locked(port)] = tensor;
    } else if (!m_weight_sharing_views.empty()) {
        m_weight_sharing_views.erase(port_key_locked(port));
    }
    set_inner_tensor_locked(port, tensor);
}

void ov::npuw::failsafe::InferRequest::check_tensors() const {}

std::vector<ov::SoPtr<ov::IVariableState>> ov::npuw::failsafe::InferRequest::query_state() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_inner_request_locked();
    return m_request->query_state();
}

std::vector<ov::ProfilingInfo> ov::npuw::failsafe::InferRequest::get_profiling_info() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    ensure_inner_request_locked();
    return m_request->get_profiling_info();
}

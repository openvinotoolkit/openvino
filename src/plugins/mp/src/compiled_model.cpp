// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "compiled_model.hpp"

#include <sstream>

#include "hsm_writer_handler.hpp"
#include "infer_request.hpp"
#include "mp/itt.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/hsm_deferred_writer.hpp"
#include "openvino/runtime/iattention_cache.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "remote_context.hpp"

namespace ov::mp {

namespace {
ov::SoPtr<ov::IRemoteContext> make_context(const std::vector<ov::SoPtr<ov::ICompiledModel>>& rank_compiled,
                                           const std::vector<std::string>& device_names) {
    OPENVINO_ASSERT(!rank_compiled.empty(), "[MP] compiled model has no ranks");
    auto context = rank_compiled.front()->get_context();
    if (!context._so) {
        context._so = rank_compiled.front()._so;
    }
    return {std::make_shared<RemoteContext>(device_names, std::move(context)), nullptr};
}

std::vector<ov::Output<const ov::Node>> make_inputs(const std::vector<hsm::Port>& ports) {
    std::vector<ov::Output<const ov::Node>> inputs;
    for (const auto& port : ports) {
        auto parameter = std::make_shared<ov::op::v0::Parameter>(port.type, port.shape);
        parameter->set_friendly_name(port.node_name);
        parameter->output(0).set_names(port.names);
        inputs.emplace_back(parameter->output(0));
    }
    return inputs;
}

std::vector<ov::Output<const ov::Node>> make_outputs(const std::vector<hsm::Port>& ports) {
    std::vector<ov::Output<const ov::Node>> outputs;
    for (const auto& port : ports) {
        auto producer = std::make_shared<ov::op::v0::Parameter>(port.type, port.shape);
        producer->output(0).set_names(port.names);
        auto result = std::make_shared<ov::op::v0::Result>(producer);
        result->set_friendly_name(port.node_name);
        result->output(0).set_names(port.names);
        outputs.emplace_back(result->output(0));
    }
    return outputs;
}
}  // namespace

CompiledModel::CompiledModel(const std::shared_ptr<const ov::Model>& model,
                             const std::shared_ptr<const ov::IPlugin>& plugin,
                             std::vector<ov::SoPtr<ov::ICompiledModel>>&& rank_compiled,
                             std::vector<std::string>&& device_names,
                             std::vector<std::string> device_keys,
                             std::vector<std::string>&& sharded_state_ids,
                             uint32_t state_replicas,
                             bool loaded_from_cache,
                             const MPConfig& config,
                             const ImportedPorts& imported_ports)
    : ov::ICompiledModel(model, plugin, make_context(rank_compiled, device_names)),
      m_rank_compiled(std::move(rank_compiled)),
      m_device_names(std::move(device_names)),
      m_sharded_state_ids(std::move(sharded_state_ids)),
      m_state_replicas(state_replicas),
      m_imported_inputs(make_inputs(imported_ports.inputs)),
      m_imported_outputs(make_outputs(imported_ports.outputs)),
      m_loaded_from_cache(loaded_from_cache),
      m_config(config),
      m_device_locks(std::move(device_keys)) {
    OPENVINO_ASSERT(!m_rank_compiled.empty(), "[MP] compiled model has no ranks");
    OPENVINO_ASSERT(m_rank_compiled.size() == m_device_names.size(),
                    "[MP] ",
                    m_rank_compiled.size(),
                    " rank models against ",
                    m_device_names.size(),
                    " device names");
    OPENVINO_ASSERT(inputs().size() == m_rank_compiled.front()->inputs().size() &&
                        outputs().size() == m_rank_compiled.front()->outputs().size(),
                    "[MP] the model has ",
                    inputs().size(),
                    " inputs and ",
                    outputs().size(),
                    " outputs, its ranks ",
                    m_rank_compiled.front()->inputs().size(),
                    " and ",
                    m_rank_compiled.front()->outputs().size());

    m_cache_controller = CacheController::create(m_rank_compiled, m_device_names, plugin->get_core(), m_state_replicas);
}

const std::vector<ov::Output<const ov::Node>>& CompiledModel::inputs() const {
    const auto& own = ov::ICompiledModel::inputs();
    return own.empty() ? m_imported_inputs : own;
}

const std::vector<ov::Output<const ov::Node>>& CompiledModel::outputs() const {
    const auto& own = ov::ICompiledModel::outputs();
    return own.empty() ? m_imported_outputs : own;
}

std::shared_ptr<ov::ISyncInferRequest> CompiledModel::create_sync_infer_request() const {
    return std::make_shared<InferRequest>(std::static_pointer_cast<const CompiledModel>(shared_from_this()));
}

void CompiledModel::export_model(std::ostream& stream) const {
    OV_ITT_SCOPED_TASK_BASE(itt::domains::mp_plugin, "MP::export_model");
    std::ostringstream metadata;
    hsm::write_count(metadata, m_rank_compiled.size(), hsm::max_world_size, "ranks");
    hsm::write_trivial<uint32_t>(metadata, static_cast<uint32_t>(m_config.get_parallelism()));
    hsm::write_count(metadata, m_sharded_state_ids.size(), hsm::max_sharded_states, "sharded states");
    hsm::write_trivial<uint32_t>(metadata, m_state_replicas);
    for (const auto& name : m_device_names) {
        hsm::write_string(metadata, name);
    }
    for (const auto& id : m_sharded_state_ids) {
        hsm::write_string(metadata, id, hsm::max_variable_id_length);
    }
    for (const auto* ports : {&inputs(), &outputs()}) {
        hsm::write_count(metadata, ports->size(), hsm::max_ports, "ports of one direction");
        for (const auto& port : *ports) {
            hsm::write_port(metadata, port);
        }
    }

    HsmWriterHandler handler{stream, metadata.str(), m_rank_compiled};
    auto writer = runtime::hsm::DeferredWriter::open(stream);
    OPENVINO_ASSERT(writer, "[MP] export_model needs a seekable stream");
    writer->add_sections({&handler});
    const auto error = writer->finalize();
    OPENVINO_ASSERT(!error, "[MP] export_model failed: ", error.message());
}

std::shared_ptr<const ov::Model> CompiledModel::get_runtime_model() const {
    OPENVINO_ASSERT(!m_rank_compiled.empty(), "[MP] No compiled models");
    return m_rank_compiled[0]->get_runtime_model();
}

void CompiledModel::set_property(const ov::AnyMap&) {
    OPENVINO_NOT_IMPLEMENTED;
}

void CompiledModel::release_memory() {
    // Whatever caches the rank models hold live in their own plugins;
    // the MP wrapper owns nothing releasable of its own.
    for (const auto& rank : m_rank_compiled) {
        rank->release_memory();
    }
}

ov::Any CompiledModel::get_property(const std::string& name) const {
    if (name == ov::supported_properties.name()) {
        std::vector<ov::PropertyName> properties{
            ov::PropertyName{ov::supported_properties.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::loaded_from_cache.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::execution_devices.name(), ov::PropertyMutability::RO},
            ov::PropertyName{ov::runtime_requirements.name(), ov::PropertyMutability::RO},
        };

        const auto rank_properties = m_rank_compiled.front()->get_property(name);
        for (const auto& property : rank_properties.as<std::vector<ov::PropertyName>>()) {
            const auto known = std::find(properties.begin(), properties.end(), property);
            if (known == properties.end()) {
                properties.emplace_back(property, ov::PropertyMutability::RO);
            }
        }
        return properties;
    }

    if (name == ov::loaded_from_cache.name()) {
        return m_loaded_from_cache;
    }

    if (name == ov::execution_devices.name()) {
        return m_device_names;
    }

    if (name == ov::runtime_requirements.name()) {
        return hsm::build_runtime_requirements();
    }

    if (name == ov::mp::internal::world_size.name()) {
        return static_cast<uint32_t>(m_rank_compiled.size());
    }

    if (name == ov::internal::supported_properties.name()) {
        std::vector<ov::PropertyName> properties{
            ov::PropertyName{ov::mp::internal::world_size.name(), ov::PropertyMutability::RO}};
        if (m_cache_controller) {
            properties.emplace_back(ov::internal::attention_cache.name(), ov::PropertyMutability::RO);
        }
        return properties;
    }

    if (name == ov::internal::attention_cache.name()) {
        // Absent on models that do not use a paged-attention cache: a caller
        // finding nothing here has to keep allocating the cache itself.
        OPENVINO_ASSERT(m_cache_controller, "[MP] This model has no paged-attention cache to hand over");
        return decltype(ov::internal::attention_cache)::value_type{m_cache_controller};
    }

    return m_rank_compiled.front()->get_property(name);
}

}  // namespace ov::mp

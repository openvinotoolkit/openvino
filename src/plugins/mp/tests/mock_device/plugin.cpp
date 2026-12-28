// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <sstream>

#include "common_test_utils/file_utils.hpp"
#include "mock_device.hpp"
#include "openvino/core/except.hpp"
#include "openvino/op/util/mp_collective_base.hpp"
#include "openvino/runtime/device_id_parser.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"
#include "openvino/util/shared_object.hpp"

namespace ov::test::mp_mock {
namespace {

std::mutex registry_mutex;
/// Device name -> whether the plugin registered as it implements the collective contract.
std::map<std::string, bool> registered_collectives;

/// Removes `property` from `params` and returns its value, if it was there.
template <typename T, ov::PropertyMutability M>
std::optional<T> take(ov::AnyMap& params, const ov::Property<T, M>& property) {
    const auto it = params.find(property.name());
    if (it == params.end())
        return std::nullopt;
    auto value = it->second.template as<T>();
    params.erase(it);
    return value;
}

std::string device_id(const ov::AnyMap& properties) {
    const auto it = properties.find(ov::device::id.name());
    return it == properties.end() ? std::string{} : it->second.as<std::string>();
}

}  // namespace

std::string Plugin::device_name(size_t id) const {
    return get_device_name() + "." + std::to_string(id);
}

Plugin::DeviceGroup Plugin::describe(const std::vector<std::string>& names) const {
    DeviceGroup group;
    for (const auto& name : names) {
        const ov::DeviceIDParser parser(name);
        if (parser.get_device_name() != get_device_name()) {
            group.problem = "device " + name + " of the device group is not a " + get_device_name() + " device";
            return group;
        }
        const auto id = find_device(parser.get_device_id());
        if (!id) {
            group.problem = "device " + name + " of the device group does not exist";
            return group;
        }
        if (std::find(group.ids.begin(), group.ids.end(), *id) != group.ids.end()) {
            group.problem = "device " + name + " appears in the device group more than once";
            return group;
        }
        group.ids.push_back(*id);
    }
    return group;
}

std::string Plugin::support(const DeviceGroup& group, const std::string& backend) const {
    if (!group.problem.empty())
        return group.problem;
    if (backend != ov::mp::auto_backend && backend != host_backend)
        return "unknown communication backend " + backend + "; the device group has " + host_backend;
    return settings().unsupported_reason;
}

bool Plugin::has_collectives() const {
    std::lock_guard<std::mutex> lock(registry_mutex);
    const auto it = registered_collectives.find(get_device_name());
    return it == registered_collectives.end() || it->second;
}

ov::Any Plugin::query_collectives(const std::string& name, const ov::AnyMap& arguments) const {
    const auto names = arguments.find(ov::mp::internal::device_group.name());
    OPENVINO_ASSERT(names != arguments.end(),
                    "[MOCK] ",
                    name,
                    " needs the device group as argument ",
                    ov::mp::internal::device_group.name());
    const auto group = describe(names->second.as<std::vector<std::string>>());
    if (name == ov::mp::internal::communication_backends.name()) {
        if (!support(group, ov::mp::auto_backend).empty())
            return std::vector<std::string>{};
        return std::vector<std::string>{host_backend};
    }
    const auto backend = arguments.find(ov::mp::internal::communication_backend.name());
    return support(group,
                   backend == arguments.end() ? std::string{ov::mp::auto_backend} : backend->second.as<std::string>());
}

std::shared_ptr<Context> Plugin::create_mp_context(const ov::AnyMap& params) const {
    ov::AnyMap rest = params;
    const auto names = take(rest, ov::mp::internal::device_group).value();
    const auto groups = take(rest, ov::mp::internal::groups);
    OPENVINO_ASSERT(groups.has_value(),
                    "[MOCK] ",
                    ov::mp::internal::groups.name(),
                    " is required with ",
                    ov::mp::internal::device_group.name());
    OPENVINO_ASSERT(groups->size() == 1 && groups->count(0) == 1,
                    "[MOCK] only collective group 0 is supported, got ",
                    groups->size(),
                    " group(s)");
    const auto& group = groups->at(0);
    OPENVINO_ASSERT(group.exchange != nullptr, "[MOCK] collective group 0 has no exchange endpoint");
    const auto channels = take(rest, ov::mp::internal::channels).value_or(1);
    const auto staging_bytes = take(rest, ov::mp::internal::communication_buffer_size).value_or(0);
    const auto timeout_ms = take(rest, ov::mp::internal::communication_timeout_ms).value_or(int64_t{5000});
    OPENVINO_ASSERT(timeout_ms >= 0,
                    "[MOCK] ",
                    ov::mp::internal::communication_timeout_ms.name(),
                    " must not be negative, got ",
                    timeout_ms);
    auto& own = device(take(rest, ov::device::id).value_or(std::string{}));
    OPENVINO_ASSERT(rest.empty(), "[MOCK] unsupported parameter of an MP context: ", rest.begin()->first);

    const auto world_size = group.exchange->world_size();
    const auto rank = group.exchange->rank();
    OPENVINO_ASSERT(names.size() == world_size,
                    "[MOCK] the device group lists ",
                    names.size(),
                    " devices for ",
                    world_size,
                    " ranks");
    OPENVINO_ASSERT(rank < world_size, "[MOCK] invalid rank ", rank, " of ", world_size);
    const auto devices = describe(names);
    const auto problem = support(devices, group.backend);
    OPENVINO_ASSERT(problem.empty(), "[MOCK] ", problem);
    OPENVINO_ASSERT(devices.ids[rank] == own.id(),
                    "[MOCK] rank ",
                    rank,
                    " runs on ",
                    names[rank],
                    " by the group, but its context is created on ",
                    device_name(own.id()));

    auto communicator = std::make_shared<Communicator>(group.exchange,
                                                       own,
                                                       channels,
                                                       std::chrono::milliseconds{timeout_ms},
                                                       staging_bytes);
    ov::AnyMap properties{{ov::device::id.name(), std::to_string(own.id())},
                          {ov::mp::internal::device_group.name(), names},
                          {ov::mp::internal::communication_backend.name(), std::string{host_backend}},
                          {ov::mp::internal::channels.name(), channels},
                          {ov::mp::internal::communication_buffer_size.name(), staging_bytes},
                          {ov::mp::internal::communication_timeout_ms.name(), timeout_ms}};
    return std::make_shared<Context>(device_name(own.id()), own, std::move(communicator), std::move(properties));
}

ov::SoPtr<ov::IRemoteContext> Plugin::create_context(const ov::AnyMap& remote_properties) const {
    if (remote_properties.count(ov::mp::internal::device_group.name()) != 0 && has_collectives())
        return create_mp_context(remote_properties);
    ov::AnyMap rest = remote_properties;
    auto& own = device(take(rest, ov::device::id).value_or(std::string{}));
    OPENVINO_ASSERT(rest.empty(), "[MOCK] unsupported context parameter ", rest.begin()->first);
    return std::make_shared<Context>(device_name(own.id()),
                                     own,
                                     nullptr,
                                     ov::AnyMap{{ov::device::id.name(), std::to_string(own.id())}});
}

ov::SoPtr<ov::IRemoteContext> Plugin::get_default_context(const ov::AnyMap& remote_properties) const {
    auto& own = device(device_id(remote_properties));
    std::lock_guard<std::mutex> lock(m_mutex);
    m_default_contexts.resize(device_count);
    auto& context = m_default_contexts[own.id()];
    if (!context) {
        context = std::make_shared<Context>(device_name(own.id()),
                                            own,
                                            nullptr,
                                            ov::AnyMap{{ov::device::id.name(), std::to_string(own.id())}});
    }
    return context;
}

std::shared_ptr<ov::ICompiledModel> Plugin::compile_model(const std::shared_ptr<const ov::Model>& model,
                                                          const ov::AnyMap& properties) const {
    return compile_model(model, properties, get_default_context({{ov::device::id.name(), device_id(properties)}}));
}

std::shared_ptr<ov::ICompiledModel> Plugin::compile_model(const std::shared_ptr<const ov::Model>& model,
                                                          const ov::AnyMap& properties,
                                                          const ov::SoPtr<ov::IRemoteContext>& context) const {
    const auto mock = std::dynamic_pointer_cast<Context>(context._ptr);
    OPENVINO_ASSERT(mock, "[MOCK] the context is not a context of ", get_device_name());
    if (const auto id = device_id(properties); !id.empty()) {
        OPENVINO_ASSERT(device(id).id() == mock->device().id(),
                        "[MOCK] the model is compiled for ",
                        device_name(device(id).id()),
                        " with a context of ",
                        mock->get_device_name());
    }
    Config config;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        config = m_config;
    }
    config.set(properties);
    return std::make_shared<CompiledModel>(prepare_model(model, config), shared_from_this(), context, config);
}

void Plugin::set_property(const ov::AnyMap& properties) {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_config.set(properties);
}

ov::Any Plugin::get_property(const std::string& name, const ov::AnyMap& arguments) const {
    constexpr auto ro = ov::PropertyMutability::RO;
    constexpr auto rw = ov::PropertyMutability::RW;
    if (name == ov::supported_properties.name()) {
        return std::vector<ov::PropertyName>{ov::PropertyName{ov::supported_properties.name(), ro},
                                             ov::PropertyName{ov::available_devices.name(), ro},
                                             ov::PropertyName{ov::device::full_name.name(), ro},
                                             ov::PropertyName{ov::device::capabilities.name(), ro},
                                             ov::PropertyName{ov::device::uuid.name(), ro},
                                             ov::PropertyName{ov::device::architecture.name(), ro},
                                             ov::PropertyName{ov::device::id.name(), rw},
                                             ov::PropertyName{ov::num_streams.name(), rw},
                                             ov::PropertyName{ov::hint::inference_precision.name(), rw},
                                             ov::PropertyName{ov::hint::execution_mode.name(), rw},
                                             ov::PropertyName{ov::enable_profiling.name(), rw}};
    }
    if (name == ov::internal::supported_properties.name()) {
        std::vector<ov::PropertyName> internal{ov::PropertyName{ov::internal::caching_properties.name(), ro},
                                               ov::PropertyName{ov::internal::caching_with_mmap.name(), ro}};
        if (has_collectives()) {
            internal.emplace_back(ov::mp::internal::communication_support.name(), ro);
            internal.emplace_back(ov::mp::internal::communication_backends.name(), ro);
            internal.emplace_back(ov::mp::internal::device_memory.name(), ro);
        }
        return internal;
    }
    if (name == ov::internal::caching_properties.name()) {
        return std::vector<ov::PropertyName>{ov::PropertyName{ov::device::architecture.name(), ro},
                                             ov::PropertyName{ov::hint::inference_precision.name(), rw},
                                             ov::PropertyName{ov::hint::execution_mode.name(), rw}};
    }
    if (name == ov::available_devices.name()) {
        std::vector<std::string> ids;
        for (size_t id = 0; id < device_count; ++id)
            ids.push_back(std::to_string(id));
        return ids;
    }
    if (name == ov::internal::caching_with_mmap.name())
        return true;
    if (has_collectives() && (name == ov::mp::internal::communication_backends.name() ||
                              name == ov::mp::internal::communication_support.name())) {
        return query_collectives(name, arguments);
    }
    const auto& own = device(device_id(arguments));
    if (name == ov::device::full_name.name())
        return "Mock device " + device_name(own.id());
    if (name == ov::device::capabilities.name())
        return std::vector<std::string>{ov::device::capability::FP32, ov::device::capability::EXPORT_IMPORT};
    if (name == ov::device::uuid.name()) {
        ov::device::UUID uuid{};
        const std::string tag = get_device_name();
        std::copy_n(tag.begin(), std::min(tag.size(), uuid.uuid.size() - 1), uuid.uuid.begin());
        uuid.uuid.back() = static_cast<uint8_t>(own.id());
        return uuid;
    }
    if (name == ov::device::architecture.name())
        return get_device_name();
    if (name == ov::device::id.name())
        return std::to_string(own.id());
    if (name == ov::mp::internal::device_memory.name() && has_collectives())
        return own.memory();
    std::lock_guard<std::mutex> lock(m_mutex);
    if (name == ov::num_streams.name())
        return ov::streams::Num(static_cast<int32_t>(m_config.num_streams));
    if (name == ov::hint::inference_precision.name())
        return m_config.inference_precision;
    if (name == ov::hint::execution_mode.name())
        return m_config.execution_mode;
    if (name == ov::enable_profiling.name())
        return m_config.enable_profiling;
    OPENVINO_THROW("[MOCK] unsupported property ", name);
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(std::istream& model, const ov::AnyMap& properties) const {
    return import_model(model, get_default_context({{ov::device::id.name(), device_id(properties)}}), properties);
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(std::istream& model,
                                                         const ov::SoPtr<ov::IRemoteContext>& context,
                                                         const ov::AnyMap& properties) const {
    ov::AnyMap config;
    const auto read = read_blob(model, properties, config);
    for (const auto& [name, value] : properties)
        config[name] = value;
    return compile_model(read, config, context);
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(const ov::Tensor& model, const ov::AnyMap& properties) const {
    std::istringstream stream(std::string(static_cast<const char*>(model.data()), model.get_byte_size()));
    return import_model(stream, properties);
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(const ov::Tensor& model,
                                                         const ov::SoPtr<ov::IRemoteContext>& context,
                                                         const ov::AnyMap& properties) const {
    std::istringstream stream(std::string(static_cast<const char*>(model.data()), model.get_byte_size()));
    return import_model(stream, context, properties);
}

ov::SupportedOpsMap Plugin::query_model(const std::shared_ptr<const ov::Model>& model, const ov::AnyMap&) const {
    const bool collectives = has_collectives();
    ov::SupportedOpsMap supported;
    for (const auto& op : model->get_ordered_ops()) {
        const auto collective = ov::as_type_ptr<ov::op::util::MPCollectiveBase>(op);
        if (!collective || (collectives && unsupported(*collective).empty()))
            supported.emplace(op->get_friendly_name(), get_device_name());
    }
    return supported;
}

void register_devices(ov::Core& core, const std::string& name, bool collectives) {
    static std::mutex mutex;
    static std::shared_ptr<void> engine;
    // The mock engine keeps a raw pointer to each injected plugin and hands them out one per load, in any order: the
    // plugin takes its behavior from the name it is loaded as.
    static std::vector<std::shared_ptr<ov::IPlugin>> plugins;
    std::lock_guard<std::mutex> lock(mutex);
    {
        std::lock_guard<std::mutex> registry_lock(registry_mutex);
        registered_collectives[name] = collectives;
    }
    const auto path = ov::test::utils::get_mock_engine_path();
    if (!engine)
        engine = ov::util::load_shared_object(path);
    auto plugin = std::make_shared<Plugin>();
    ov::test::utils::make_std_function<void(ov::IPlugin*)>(engine, "InjectPlugin")(plugin.get());
    plugins.push_back(std::move(plugin));
    core.register_plugin(path.string(), name);
}

}  // namespace ov::test::mp_mock

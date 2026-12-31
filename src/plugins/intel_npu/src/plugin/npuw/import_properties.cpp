// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "import_properties.hpp"

#include <algorithm>

#include "intel_npu/config/npuw.hpp"
#include "openvino/runtime/icore.hpp"
#include "openvino/runtime/internal_properties.hpp"

namespace ov {
namespace npuw {
namespace import_props {

namespace {

// Properties which only make sense for the top-level import itself, which control the format of
// the blob a submodel exports or reads, or which change the state of the whole plugin, and so must
// not reach the submodels. NPU_EXPORT_RAW_BLOB is the format case: the NPUW container is made of
// the submodels' default (metadata carrying) blobs, so a raw child blob would make the next export
// unreadable (NPU_IMPORT_RAW_BLOB is its import counterpart). LOG_LEVEL and
// NPU_DISABLE_IDLE_MEMORY_PRUNING are process-wide: the top-level import already applied the ones
// it was given, and replaying a saved one in every submodel import would change the plugin state
// of the process for good.
bool is_top_level_import_property(const std::string& key) {
    static const std::unordered_set<std::string> top_level_only = {ov::cache_encryption_callbacks.name(),
                                                                   ov::cache_dir.name(),
                                                                   ov::weights_path.name(),
                                                                   ov::loaded_from_cache.name(),
                                                                   ov::hint::compiled_blob.name(),
                                                                   ov::hint::model.name(),
                                                                   ov::device::id.name(),
                                                                   ov::device::priorities.name(),
                                                                   ov::intel_npu::use_npuw.name(),
                                                                   ov::intel_npu::compiler_type.name(),
                                                                   ov::internal::model_sharing_context.name(),
                                                                   ov::intel_npu::export_raw_blob.name(),
                                                                   ov::intel_npu::import_raw_blob.name(),
                                                                   ov::intel_npu::disable_version_check.name(),
                                                                   ov::log::level.name(),
                                                                   ov::intel_npu::disable_idle_memory_prunning.name()};
    return top_level_only.count(key) != 0;
}

bool is_process_wide_property(const std::string& key) {
    return key == ov::log::level.name() || key == ov::intel_npu::disable_idle_memory_prunning.name();
}

template <typename Predicate>
void erase_keys_if(ov::AnyMap& props, const Predicate& predicate) {
    for (auto it = props.begin(); it != props.end();) {
        it = predicate(it->first) ? props.erase(it) : std::next(it);
    }
}

}  // namespace

void erase_top_level_properties(ov::AnyMap& config) {
    erase_keys_if(config, is_top_level_import_property);
}

void erase_process_wide_properties(std::unordered_map<std::string, ov::AnyMap>& devices) {
    for (auto& device : devices) {
        erase_keys_if(device.second, is_process_wide_property);
    }
}

void erase_compile_time_properties(ov::AnyMap& config, const std::unordered_set<std::string>& compile_time_properties) {
    erase_keys_if(config, [&](const std::string& key) {
        return compile_time_properties.count(key) != 0;
    });
}

ov::AnyMap drop_unsupported_runtime_options(ov::AnyMap properties, const std::shared_ptr<const ov::IPlugin>& plugin) {
    for (const auto& key : {std::string(ov::intel_npu::turbo.name()), std::string(ov::workload_type.name())}) {
        if (properties.count(key) == 0) {
            continue;
        }
        try {
            // An empty compiler type asks for runtime support only, as the plugin's import does
            plugin->get_property(key, {{ov::intel_npu::compiler_type.name(), ov::Any()}});
        } catch (const std::exception&) {
            LOG_WARN("Property '" << key << "' is not supported on this device, ignoring it");
            properties.erase(key);
        }
    }
    return properties;
}

std::unordered_set<std::string> get_compile_time_properties(const std::shared_ptr<const ov::IPlugin>& plugin) {
    try {
        const auto keys = plugin->get_property(ov::intel_npu::compile_time_properties.name(), ov::AnyMap{})
                              .as<std::vector<std::string>>();
        return {keys.begin(), keys.end()};
    } catch (const std::exception& ex) {
        LOG_WARN("Can't query the plugin's compile-time properties, applying all import properties: " << ex.what());
        return {};
    }
}

ov::AnyMap filter_importable_properties(const ov::AnyMap& properties,
                                        const std::unordered_set<std::string>& compile_time_properties) {
    ov::AnyMap result;
    for (const auto& [key, value] : properties) {
        if (key.find("NPUW") == key.npos && !is_top_level_import_property(key) &&
            compile_time_properties.count(key) == 0) {
            result[key] = value;
        }
    }
    return result;
}

ov::AnyMap normalize_import_properties(const ov::AnyMap& properties) {
    ov::AnyMap result;
    for (const auto& [key, value] : properties) {
        try {
            ov::npuw::s11n::anyToString(value);
            result[key] = value;
            continue;
        } catch (const std::exception&) {
            // fall through to the string conversion
        }
        std::string str;
        try {
            str = value.as<std::string>();
        } catch (const std::exception&) {
            str.clear();
        }
        if (str.empty()) {
            LOG_WARN("Import property '" << key << "' has a type which can't be stored in the blob, ignoring it");
        } else {
            result[key] = ov::Any(str);
        }
    }
    return result;
}

std::optional<bool> as_enabled(const ov::Any& value) {
    try {
        return value.as<bool>();
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

void add_effective_profiling_type(ov::AnyMap& props, const std::function<std::string()>& effective_type) {
    const auto perf_count = props.find(ov::enable_profiling.name());
    if (perf_count == props.end() || props.count(ov::intel_npu::profiling_type.name()) != 0 ||
        !as_enabled(perf_count->second).value_or(false)) {
        return;
    }
    try {
        props[ov::intel_npu::profiling_type.name()] = ov::Any(effective_type());
    } catch (const std::exception& ex) {
        LOG_WARN("Can't save the profiling type with PERF_COUNT: " << ex.what());
    }
}

void drop_unpaired_profiling(ov::AnyMap& saved_props) {
    if (saved_props.count(ov::intel_npu::profiling_type.name()) == 0) {
        saved_props.erase(ov::enable_profiling.name());
    }
}

void pair_disabled_profiling(ov::AnyMap& props,
                             const ov::AnyMap& import_time,
                             const std::function<std::string()>& effective_type) {
    const auto perf_count = import_time.find(ov::enable_profiling.name());
    if (perf_count == import_time.end() || as_enabled(perf_count->second) != std::optional<bool>(false) ||
        props.count(ov::intel_npu::profiling_type.name()) != 0) {
        return;
    }
    try {
        props[ov::intel_npu::profiling_type.name()] = ov::Any(effective_type());
    } catch (const std::exception& ex) {
        LOG_WARN("Can't save the profiling type with PERF_COUNT: " << ex.what());
    }
}

void drop_unapplied_runtime_options(ov::AnyMap& props, const std::unordered_map<std::string, ov::AnyMap>& devices) {
    for (const auto& key : {std::string(ov::hint::model_priority.name()),
                            std::string(ov::intel_npu::turbo.name()),
                            std::string(ov::workload_type.name())}) {
        const bool received = std::any_of(devices.begin(), devices.end(), [&](const auto& device) {
            return device.second.count(key) != 0;
        });
        if (!received) {
            props.erase(key);
        }
    }
}

ov::AnyMap merge_import_properties(ov::AnyMap saved,
                                   const ov::AnyMap& import_time,
                                   const std::unordered_set<std::string>& compile_time_properties) {
    saved.erase(ov::hint::model_priority.name());
    drop_unpaired_profiling(saved);
    for (auto&& [key, value] :
         normalize_import_properties(filter_importable_properties(import_time, compile_time_properties))) {
        saved[key] = std::move(value);
    }
    return saved;
}

ov::AnyMap legacy_child_import_config(const ov::AnyMap& config, bool require_sequential) {
    ov::AnyMap result;
    if (const auto it = config.find("NPU_RUN_INFERENCES_SEQUENTIALLY"); require_sequential && it != config.end()) {
        result.insert(*it);
    }
    return result;
}

std::vector<std::vector<std::string>> import_property_groups(const ov::AnyMap& config, const ov::AnyMap& legacy) {
    const auto& perf_count = ov::enable_profiling.name();
    const auto& profiling_type = ov::intel_npu::profiling_type.name();
    std::vector<std::vector<std::string>> groups;
    std::vector<std::string> profiling;
    for (const auto& entry : config) {
        const auto& key = entry.first;
        if (legacy.count(key) != 0) {
            continue;
        }
        (key == perf_count || key == profiling_type ? profiling : groups.emplace_back()).push_back(key);
    }
    if (!profiling.empty()) {
        groups.push_back(std::move(profiling));
    }
    return groups;
}

ov::SoPtr<ov::ICompiledModel> import_child_model(const std::shared_ptr<const ov::IPlugin>& plugin,
                                                 const std::string& blob,
                                                 const std::string& device,
                                                 const ov::AnyMap& config,
                                                 const std::shared_ptr<ImportTracker>& tracker) {
    return import_with_fallback(
        [&](const ov::AnyMap& cfg) {
            std::stringstream stream(blob, std::ios::in | std::ios::out | std::ios::binary);
            return plugin->get_core()->import_model(stream, device, cfg);
        },
        config,
        device,
        tracker.get());
}

void drop_refused_properties(ov::AnyMap& props,
                             std::unordered_map<std::string, ov::AnyMap>& devices,
                             const ImportTracker& tracker) {
    const auto outcomes = tracker.outcomes();
    std::unordered_set<std::string> refused;
    for (const auto& [device, outcome] : outcomes) {
        const auto device_props = devices.find(device);
        for (const auto& key : outcome.dropped) {
            if (outcome.kept.count(key) != 0) {
                continue;
            }
            refused.insert(key);
            if (device_props != devices.end()) {
                device_props->second.erase(key);
            }
        }
    }
    for (const auto& key : refused) {
        // a device without an imported submodel (e.g. an unused one of NPUW_DEVICES) doesn't use it
        const bool used = std::any_of(outcomes.begin(), outcomes.end(), [&](const auto& outcome) {
            const auto device = devices.find(outcome.first);
            return device != devices.end() && device->second.count(key) != 0;
        });
        if (!used) {
            props.erase(key);
        }
    }
}

void drop_unapplied_runtime_options(ov::AnyMap& props,
                                    const std::unordered_map<std::string, ov::AnyMap>& devices,
                                    const ImportTracker& tracker) {
    const auto outcomes = tracker.outcomes();
    if (outcomes.empty()) {
        return;
    }
    std::unordered_map<std::string, ov::AnyMap> imported;
    for (const auto& outcome : outcomes) {
        if (const auto device = devices.find(outcome.first); device != devices.end()) {
            imported.insert(*device);
        }
    }
    drop_unapplied_runtime_options(props, imported);
}

bool reports_plugin_default(const std::string& key) {
    return key == ov::intel_npu::turbo.name() || key == ov::workload_type.name() ||
           key == ov::intel_npu::profiling_type.name();
}

ov::AnyMap get_plugin_defaults(const std::shared_ptr<const ov::IPlugin>& plugin) {
    ov::AnyMap result;
    for (const auto& key : {std::string(ov::intel_npu::turbo.name()),
                            std::string(ov::workload_type.name()),
                            std::string(ov::intel_npu::profiling_type.name())}) {
        try {
            result[key] = plugin->get_property(key, ov::AnyMap{});
        } catch (const std::exception&) {
            // not supported by this platform
        }
    }
    // Kept as a string: it is read concurrently, and reading a typed ov::Any as a string writes to it
    if (const auto it = result.find(ov::intel_npu::profiling_type.name()); it != result.end()) {
        it->second = ov::Any(it->second.as<std::string>());
    }
    return result;
}

ov::AnyMap make_exported_properties(ov::AnyMap props, const std::function<std::string()>& effective_profiling_type) {
    add_effective_profiling_type(props, effective_profiling_type);
    // Any value the serializer can't store (a typed ov::intel_npu::ProfilingType or
    // ov::hint::ExecutionMode given at compile time, ...) is written in its string form
    return normalize_import_properties(props);
}

}  // namespace import_props
}  // namespace npuw
}  // namespace ov

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

// Helpers which decide what happens to the properties of core.import_model() for an NPUW blob:
// which of them reach the submodels, which are remembered by the compiled model, and how they are
// stored when the model is exported again. Kept header-only and free of the CompiledModel state,
// so they can be unit tested without a device.

#include <algorithm>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "import_tracker.hpp"
#include "intel_npu/config/npuw.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "logging.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/icore.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov {
namespace npuw {
namespace import_props {

// Properties which only make sense for the top-level import itself, which control the format of
// the blob a submodel exports or reads, or which change the state of the whole plugin, and so must
// not reach the submodels. NPU_EXPORT_RAW_BLOB is the format case: the NPUW container is made of
// the submodels' default (metadata carrying) blobs, so a raw child blob would make the next export
// unreadable (NPU_IMPORT_RAW_BLOB is its import counterpart). LOG_LEVEL and
// NPU_DISABLE_IDLE_MEMORY_PRUNING are process-wide: the top-level import already applied the ones
// it was given, and replaying a saved one in every submodel import would change the plugin state
// of the process for good.
inline bool is_top_level_import_property(const std::string& key) {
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

// Options of the NPU plugin which have no effect on an imported model.
// If the plugin can't tell, none is excluded.
inline std::unordered_set<std::string> get_compile_time_properties(const std::shared_ptr<const ov::IPlugin>& plugin) {
    try {
        const auto keys = plugin->get_property(ov::intel_npu::compile_time_properties.name(), ov::AnyMap{})
                              .as<std::vector<std::string>>();
        return {keys.begin(), keys.end()};
    } catch (const std::exception& ex) {
        LOG_WARN("Can't query the plugin's compile-time properties, applying all import properties: " << ex.what());
        return {};
    }
}

// Select the import-time properties which are applied to an imported NPUW blob and its submodels:
// everything except NPUW options (they are baked into the blob), the top-level-only properties and
// the compile-time-only options of the plugin (the blob keeps the values it was compiled with).
// What remains is further filtered per device by get_properties_per_device().
inline ov::AnyMap filter_importable_properties(const ov::AnyMap& properties,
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

// The values of the properties are stored in the blob, so each one must be representable by
// ov::npuw::s11n::anyToString(). A value of another type (ov::hint::Priority, ov::WorkloadType,
// ov::intel_npu::ProfilingType, ...) is replaced by its string form, which the existing STRING tag
// stores and the property getters parse back with as<T>(). Used for the import-time values and on export.
inline ov::AnyMap normalize_import_properties(const ov::AnyMap& properties) {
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

// PERF_COUNT may be a bool or a string such as "YES"; nullopt when the value can't be read
inline std::optional<bool> as_enabled(const ov::Any& value) {
    try {
        return value.as<bool>();
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

// Save the profiling mode next to a saved PERF_COUNT=YES: with NPU_PROFILING_TYPE=INFER the graph has
// no layer instrumentation, so replaying PERF_COUNT=YES in the default (MODEL) mode would make the
// submodels reject it at inference. 'effective_type' is the mode the submodels use, not the Core's
// current default (see CompiledModel::effective_profiling_type()). A mode saved already is kept.
inline void add_effective_profiling_type(ov::AnyMap& props, const std::function<std::string()>& effective_type) {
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

// A saved PERF_COUNT without its profiling mode (a blob exported before the mode was saved, or one
// compiled without profiling) is not replayed, on or off: replaying YES may make the submodels
// reject an INFER-compiled graph, and replaying NO would switch off the counters a Core default of
// YES gave such blobs before. They follow the Core's settings, as they did. Run it on the saved
// properties only, so a PERF_COUNT given on import still applies.
inline void drop_unpaired_profiling(ov::AnyMap& saved_props) {
    if (saved_props.count(ov::intel_npu::profiling_type.name()) == 0) {
        saved_props.erase(ov::enable_profiling.name());
    }
}

// The model priority is only reported when some submodel device actually received it (the
// setter does the same), e.g. a CPU-only blob ignores it. 'devices' maps a device name to the
// properties it was imported with.
inline void drop_unapplied_priority(ov::AnyMap& props, const std::unordered_map<std::string, ov::AnyMap>& devices) {
    const auto& key = ov::hint::model_priority.name();
    if (props.count(key) == 0) {
        return;
    }
    for (const auto& [device, device_props] : devices) {
        if (device_props.count(key) != 0) {
            return;
        }
    }
    props.erase(key);
}

// The properties a blob is imported with: the saved ones overridden by the import-time ones.
// The order matters, and is the reason this is one function:
//  1. the saved priority is dropped (the submodels are imported with the default one, so the
//     saved value would be reported without being used);
//  2. a saved PERF_COUNT without its profiling type is dropped, before the import-time values can supply their own;
//  3. the import-time values are filtered and made storable, then override the saved ones.
inline ov::AnyMap merge_import_properties(ov::AnyMap saved,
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

// The per-device properties which the submodels are imported with: the compile-time options are
// left out, so the options the blob was compiled with are not sent to them again.
inline std::unordered_map<std::string, ov::AnyMap> to_child_device_properties(
    const std::unordered_map<std::string, ov::AnyMap>& devices,
    const std::unordered_set<std::string>& compile_time_properties) {
    std::unordered_map<std::string, ov::AnyMap> result;
    for (const auto& [device, props] : devices) {
        result[device] = filter_importable_properties(props, compile_time_properties);
    }
    return result;
}

// Query the properties of every given device with 'query' (device -> per-device property maps). A
// device which can't be queried is skipped with a warning, so this never throws. The first result
// is kept for a repeated device name.
template <typename Query>
std::unordered_map<std::string, ov::AnyMap> query_devices_for_import(const std::vector<std::string>& devices,
                                                                     const Query& query) {
    std::unordered_map<std::string, ov::AnyMap> result;
    for (const auto& device : devices) {
        try {
            for (auto&& [name, props] : query(device)) {
                result.emplace(name, std::move(props));
            }
        } catch (const std::exception& ex) {
            LOG_WARN("Can't query the properties of '" << device << "' for the import: " << ex.what());
        }
    }
    return result;
}

// The config a submodel was imported with before the saved/import-time properties were forwarded:
// only the option NPUW itself needs.
inline ov::AnyMap legacy_child_import_config(const ov::AnyMap& config) {
    ov::AnyMap result;
    if (const auto it = config.find("NPU_RUN_INFERENCES_SEQUENTIALLY"); it != config.end()) {
        result.insert(*it);
    }
    return result;
}

// The properties which are given to a submodel together or not at all: a PERF_COUNT without the
// profiling type it was saved for may make the submodel reject its graph at inference (see
// add_effective_profiling_type()). Every other property is a group of its own, and the ones the
// legacy config has are not retried.
inline std::vector<std::vector<std::string>> import_property_groups(const ov::AnyMap& config,
                                                                    const ov::AnyMap& legacy) {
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

// Import a submodel with the forwarded properties. If the device refuses them (e.g. a saved runtime
// option the driver doesn't support), import it with the legacy config, so a blob which used to import
// keeps doing so, then add the properties back group by group and keep the accepted ones. What the
// device refused is remembered in 'tracker' (if any), so the next submodel on it imports once without
// it. 'importer' takes the config and returns the compiled model; the error of the legacy import is
// the one reported if that fails too.
template <typename Importer>
auto import_with_fallback(const Importer& importer,
                          const ov::AnyMap& config,
                          const std::string& device,
                          ImportTracker* tracker = nullptr) {
    // What an earlier submodel on this device showed it refuses isn't asked again: only the first
    // one pays for finding that out
    ov::AnyMap wanted = config;
    if (tracker != nullptr) {
        for (const auto& key : tracker->refused(device)) {
            wanted.erase(key);
        }
    }
    try {
        auto model = importer(wanted);
        if (tracker != nullptr) {
            tracker->record(device, config, wanted);
        }
        return model;
    } catch (const std::exception& ex) {
        auto applied = legacy_child_import_config(wanted);
        if (applied.size() == wanted.size()) {
            throw;
        }
        LOG_WARN("Importing a submodel on '" << device << "' with the forwarded properties failed (" << ex.what()
                                             << "), retrying without them");
        auto model = importer(applied);
        for (const auto& group : import_property_groups(wanted, applied)) {
            auto trial = applied;
            for (const auto& key : group) {
                trial[key] = wanted.at(key);
            }
            try {
                model = importer(trial);
                applied = std::move(trial);
            } catch (const std::exception& group_ex) {
                LOG_WARN("The submodel on '" << device << "' refuses " << group.front()
                                             << (group.size() > 1 ? " and its companion" : "") << " ("
                                             << group_ex.what() << "), importing it without");
            }
        }
        if (tracker != nullptr) {
            tracker->record(device, config, applied);
        }
        return model;
    }
}

// Import a submodel blob on 'device' (see import_with_fallback())
inline ov::SoPtr<ov::ICompiledModel> import_child_model(const std::shared_ptr<const ov::IPlugin>& plugin,
                                                        const std::string& blob,
                                                        const std::string& device,
                                                        const ov::AnyMap& config,
                                                        const std::shared_ptr<ImportTracker>& tracker = nullptr) {
    return import_with_fallback(
        [&](const ov::AnyMap& cfg) {
            std::stringstream stream(blob, std::ios::in | std::ios::out | std::ios::binary);
            return plugin->get_core()->import_model(stream, device, cfg);
        },
        config,
        device,
        tracker.get());
}

// Forget the properties which the submodels refused (and were imported without), so the compiled
// model neither reports nor saves what no submodel uses. 'devices' is the per-device config of the
// compiled model. A property is removed from a device when none of its submodels got it, and from
// 'props' when no device keeps it. A property some submodel did get stays, like a priority which
// only some devices receive (see drop_unapplied_priority()).
inline void drop_refused_properties(ov::AnyMap& props,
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

// The same for the devices which imported a submodel: an unused device of NPUW_DEVICES doesn't use it
inline void drop_unapplied_priority(ov::AnyMap& props,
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
    drop_unapplied_priority(props, imported);
}

// Runtime properties of a compiled model which are reported even when nothing was given at
// compile/import time: the plugin's value is returned then
inline bool reports_plugin_default(const std::string& key) {
    return key == ov::intel_npu::turbo.name() || key == ov::workload_type.name() ||
           key == ov::intel_npu::profiling_type.name();
}

// The properties written into the blob on export
inline ov::AnyMap make_exported_properties(ov::AnyMap props,
                                           const std::function<std::string()>& effective_profiling_type) {
    add_effective_profiling_type(props, effective_profiling_type);
    // Any value the serializer can't store (a typed ov::intel_npu::ProfilingType or
    // ov::hint::ExecutionMode given at compile time, ...) is written in its string form
    return normalize_import_properties(props);
}

}  // namespace import_props
}  // namespace npuw
}  // namespace ov

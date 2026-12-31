// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

// Helpers which decide what happens to the properties of core.import_model() for an NPUW blob:
// which of them reach the submodels, which are remembered by the compiled model, and how they are
// stored when the model is exported again. Kept free of the CompiledModel state, so they can be unit
// tested without a device.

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
#include "intel_npu/npu_private_properties.hpp"
#include "logging.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov {
namespace npuw {
namespace import_props {

// Options of the NPU plugin which have no effect on an imported model.
// If the plugin can't tell, none is excluded.
std::unordered_set<std::string> get_compile_time_properties(const std::shared_ptr<const ov::IPlugin>& plugin);

// Select the import-time properties which are applied to an imported NPUW blob and its submodels:
// everything except NPUW options (they are baked into the blob), the top-level-only properties and
// the compile-time-only options of the plugin (the blob keeps the values it was compiled with).
// What remains is further filtered per device by get_properties_per_device().
ov::AnyMap filter_importable_properties(const ov::AnyMap& properties,
                                        const std::unordered_set<std::string>& compile_time_properties);

// Remove the top-level-only properties from a submodel's import config. The saved ones are not
// filtered by filter_importable_properties(), and must not reach the submodels either.
void erase_top_level_properties(ov::AnyMap& config);

// Remove the process-wide properties (LOG_LEVEL, NPU_DISABLE_IDLE_MEMORY_PRUNING) from the
// per-device config of an imported model. The other settings stay.
void erase_process_wide_properties(std::unordered_map<std::string, ov::AnyMap>& devices);

// Remove the compile-time options from a config an NPU submodel is imported with: the NPU plugin
// skips them on import, so the fallback must not spend an import on probing each one.
void erase_compile_time_properties(ov::AnyMap& config, const std::unordered_set<std::string>& compile_time_properties);

// Drop the NPU_TURBO and WORKLOAD_TYPE, saved or given at import, which the plugin can't apply on
// import. It skips an unsupported NPU_TURBO without an error, so the model would report and save a
// value it doesn't use.
ov::AnyMap drop_unsupported_runtime_options(ov::AnyMap properties, const std::shared_ptr<const ov::IPlugin>& plugin);

// The values of the properties are stored in the blob, so each one must be representable by
// ov::npuw::s11n::anyToString(). A value of another type (ov::hint::Priority, ov::WorkloadType,
// ov::intel_npu::ProfilingType, ...) is replaced by its string form, which the existing STRING tag
// stores and the property getters parse back with as<T>(). Used for the import-time values and on export.
ov::AnyMap normalize_import_properties(const ov::AnyMap& properties);

// PERF_COUNT may be a bool or a string such as "YES"; nullopt when the value can't be read
std::optional<bool> as_enabled(const ov::Any& value);

// Save the profiling mode next to a saved PERF_COUNT=YES: with NPU_PROFILING_TYPE=INFER the graph has
// no layer instrumentation, so replaying PERF_COUNT=YES in the default (MODEL) mode would make the
// submodels reject it at inference. 'effective_type' is the mode the submodels use, not the Core's
// current default (see CompiledModel::effective_profiling_type()). A mode saved already is kept.
void add_effective_profiling_type(ov::AnyMap& props, const std::function<std::string()>& effective_type);

// A saved PERF_COUNT without its profiling mode (a blob exported before the mode was saved, or one
// compiled without profiling) is not replayed, on or off: replaying YES may make the submodels
// reject an INFER-compiled graph, and replaying NO would switch off the counters a Core default of
// YES gave such blobs before. They follow the Core's settings, as they did. Run it on the saved
// properties only, so a PERF_COUNT given on import still applies.
void drop_unpaired_profiling(ov::AnyMap& saved_props);

// An explicit PERF_COUNT=NO given on import needs its profiling type to be replayed after a
// re-export (see drop_unpaired_profiling()). add_effective_profiling_type() saves one only with YES,
// so it is added here, for the import-time value alone: a NO saved in the blob stays as it is.
void pair_disabled_profiling(ov::AnyMap& props,
                             const ov::AnyMap& import_time,
                             const std::function<std::string()>& effective_type);

// The model priority, NPU_TURBO and WORKLOAD_TYPE are only reported and saved when some submodel
// device actually received them (the priority setter does the same), e.g. a CPU-only blob ignores
// all three. 'devices' maps a device name to the properties it was imported with.
void drop_unapplied_runtime_options(ov::AnyMap& props, const std::unordered_map<std::string, ov::AnyMap>& devices);

// The properties a blob is imported with: the saved ones overridden by the import-time ones.
// The order matters, and is the reason this is one function:
//  1. the saved priority is dropped (the submodels are imported with the default one, so the
//     saved value would be reported without being used);
//  2. a saved PERF_COUNT without its profiling type is dropped, before the import-time values can supply their own;
//  3. the import-time values are filtered and made storable, then override the saved ones.
ov::AnyMap merge_import_properties(ov::AnyMap saved,
                                   const ov::AnyMap& import_time,
                                   const std::unordered_set<std::string>& compile_time_properties);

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
// only the option NPUW itself needs, if it needs it.
ov::AnyMap legacy_child_import_config(const ov::AnyMap& config, bool require_sequential = true);

// The properties which are given to a submodel together or not at all: a PERF_COUNT without the
// profiling type it was saved for may make the submodel reject its graph at inference (see
// add_effective_profiling_type()). Every other property is a group of its own, and the ones the
// legacy config has are not retried.
std::vector<std::vector<std::string>> import_property_groups(const ov::AnyMap& config, const ov::AnyMap& legacy);

// Import a submodel with the forwarded properties. If the device refuses them (e.g. a saved runtime
// option the driver doesn't support), import it with the legacy config, so a blob which used to import
// keeps doing so, then add the properties back group by group and keep the accepted ones. What the
// device refused is remembered in 'tracker' (if any), so the next submodel on it imports once without
// it. A device may only have the memory for one instance of the graph, so the model imported before
// is released ahead of each probe. 'importer' takes the config and returns the compiled model; the error of the legacy
// import is the one reported if that fails too.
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
        auto applied = legacy_child_import_config(wanted, tracker == nullptr || tracker->require_sequential());
        if (applied.size() == wanted.size()) {
            throw;
        }
        LOG_WARN("Importing a submodel on '" << device << "' with the forwarded properties failed (" << ex.what()
                                             << "), retrying without them");
        auto model = importer(applied);
        bool loaded = true;
        for (const auto& group : import_property_groups(wanted, applied)) {
            auto trial = applied;
            for (const auto& key : group) {
                trial[key] = wanted.at(key);
            }
            model = decltype(model){};
            try {
                model = importer(trial);
                applied = std::move(trial);
                loaded = true;
            } catch (const std::exception& group_ex) {
                LOG_WARN("The submodel on '" << device << "' refuses " << group.front()
                                             << (group.size() > 1 ? " and its companion" : "") << " ("
                                             << group_ex.what() << "), importing it without");
                loaded = false;
            }
        }
        if (!loaded) {
            model = importer(applied);
        }
        if (tracker != nullptr) {
            tracker->record(device, config, applied);
        }
        return model;
    }
}

// Import a submodel blob on 'device' (see import_with_fallback())
ov::SoPtr<ov::ICompiledModel> import_child_model(const std::shared_ptr<const ov::IPlugin>& plugin,
                                                 const std::string& blob,
                                                 const std::string& device,
                                                 const ov::AnyMap& config,
                                                 const std::shared_ptr<ImportTracker>& tracker = nullptr);

// Forget the properties which the submodels refused (and were imported without), so the compiled
// model neither reports nor saves what no submodel uses. 'devices' is the per-device config of the
// compiled model. A property is removed from a device when none of its submodels got it, and from
// 'props' when no device keeps it. A property some submodel did get stays, like a priority which
// only some devices receive (see drop_unapplied_runtime_options()).
void drop_refused_properties(ov::AnyMap& props,
                             std::unordered_map<std::string, ov::AnyMap>& devices,
                             const ImportTracker& tracker);

// The same for the devices which imported a submodel: an unused device of NPUW_DEVICES doesn't use it
void drop_unapplied_runtime_options(ov::AnyMap& props,
                                    const std::unordered_map<std::string, ov::AnyMap>& devices,
                                    const ImportTracker& tracker);

// Runtime properties of a compiled model which are reported even when nothing was given at
// compile/import time: the plugin's value is returned then
bool reports_plugin_default(const std::string& key);

// The plugin's values of the properties above, to be taken when a model is created: the submodels
// are compiled or imported with these, while the plugin's values may change later. A property which
// can't be read is left out.
ov::AnyMap get_plugin_defaults(const std::shared_ptr<const ov::IPlugin>& plugin);

// The properties written into the blob on export
ov::AnyMap make_exported_properties(ov::AnyMap props, const std::function<std::string()>& effective_profiling_type);

}  // namespace import_props
}  // namespace npuw
}  // namespace ov

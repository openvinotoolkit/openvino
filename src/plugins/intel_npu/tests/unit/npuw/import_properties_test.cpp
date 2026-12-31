// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "import_properties.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "intel_npu/config/npuw.hpp"

namespace {

using namespace ov::npuw::import_props;

// A plugin which only answers get_property() with the given function
class FakePlugin final : public ov::IPlugin {
public:
    using Getter = std::function<ov::Any(const std::string&)>;

    explicit FakePlugin(Getter getter) : m_getter(std::move(getter)) {}

    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&,
                                                      const ov::SoPtr<ov::IRemoteContext>&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>&, const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name, const ov::AnyMap& arguments) const override {
        last_arguments = arguments;
        return m_getter(name);
    }
    bool is_property_supported(const std::string&, const ov::AnyMap&) const override {
        return false;
    }
    ov::SoPtr<ov::IRemoteContext> create_context(const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }
    ov::SoPtr<ov::IRemoteContext> get_default_context(const ov::AnyMap&) const override {
        OPENVINO_THROW("Unexpected call");
    }

    mutable ov::AnyMap last_arguments;

private:
    Getter m_getter;
};

std::shared_ptr<const ov::IPlugin> make_plugin(FakePlugin::Getter getter) {
    return std::make_shared<FakePlugin>(std::move(getter));
}

const std::string kPerfCount = ov::enable_profiling.name();
const std::string kProfilingType = ov::intel_npu::profiling_type.name();
const std::string kPriority = ov::hint::model_priority.name();

struct NotSerializable {};

// Serializer round trip, as the blob does it
ov::Any through_blob(const ov::Any& value) {
    return ov::npuw::s11n::stringToAny(ov::npuw::s11n::anyToString(value));
}

TEST(ImportPropertiesTest, ProcessWideAndFormatOptionsAreNotForwarded) {
    const ov::AnyMap props{{ov::log::level.name(), "LOG_DEBUG"},
                           {ov::intel_npu::disable_idle_memory_prunning.name(), true},
                           {ov::intel_npu::import_raw_blob.name(), true},
                           {ov::intel_npu::disable_version_check.name(), true},
                           {ov::intel_npu::export_raw_blob.name(), true},
                           {kPerfCount, true}};
    const auto result = filter_importable_properties(props, {});
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result.count(kPerfCount), 1u);
}

TEST(ImportPropertiesTest, FilterKeepsOnlyApplicableProperties) {
    const ov::AnyMap props{{"NPUW_FOLD", "YES"},
                           {ov::cache_dir.name(), "d"},
                           {ov::intel_npu::export_raw_blob.name(), true},
                           {"NPU_TILES", 1},
                           {kProfilingType, "INFER"},
                           {kPerfCount, "YES"}};
    const auto result = filter_importable_properties(props, {"NPU_TILES"});
    EXPECT_EQ(result.size(), 2u);
    EXPECT_EQ(result.count(kProfilingType), 1u);
    EXPECT_EQ(result.count(kPerfCount), 1u);
}

TEST(ImportPropertiesTest, ProfilingTypeIsSavedOnlyWithEnabledPerfCount) {
    const auto infer = [] {
        return std::string("INFER");
    };
    ov::AnyMap enabled{{kPerfCount, true}};
    add_effective_profiling_type(enabled, infer);
    ASSERT_EQ(enabled.count(kProfilingType), 1u);
    EXPECT_EQ(through_blob(enabled.at(kProfilingType)).as<ov::intel_npu::ProfilingType>(),
              ov::intel_npu::ProfilingType::INFER);

    ov::AnyMap disabled{{kPerfCount, false}};
    add_effective_profiling_type(disabled, infer);
    EXPECT_EQ(disabled.count(kProfilingType), 0u);

    // a type which can't be read is not saved, and the export goes on
    ov::AnyMap unreadable{{kPerfCount, true}};
    EXPECT_NO_THROW(add_effective_profiling_type(unreadable, []() -> std::string {
        OPENVINO_THROW("no such property");
    }));
    EXPECT_EQ(unreadable.count(kProfilingType), 0u);

    // a saved type is not replaced by the current one
    ov::AnyMap saved{{kPerfCount, true}, {kProfilingType, std::string("MODEL")}};
    add_effective_profiling_type(saved, infer);
    EXPECT_EQ(saved.at(kProfilingType).as<std::string>(), "MODEL");
}

TEST(ImportPropertiesTest, SavedPerfCountIsReplayedOnlyWithItsProfilingType) {
    // a saved PERF_COUNT without its type (on or off) is not replayed, an explicit one given on import is
    for (const bool value : {true, false}) {
        const ov::AnyMap unpaired{{kPerfCount, value}};
        EXPECT_EQ(merge_import_properties(unpaired, {}, {}).count(kPerfCount), 0u);
        const auto overridden = merge_import_properties(unpaired, {{kPerfCount, true}}, {});
        ASSERT_EQ(overridden.count(kPerfCount), 1u);
        EXPECT_TRUE(overridden.at(kPerfCount).as<bool>());
    }
    // a pair saved by an export is kept
    const ov::AnyMap current{{kPerfCount, true}, {kProfilingType, std::string("INFER")}};
    EXPECT_EQ(merge_import_properties(current, {}, {}).size(), 2u);
}

TEST(ImportPropertiesTest, PerfCountDisabledOnImportSurvivesAReExport) {
    const auto model_type = [] {
        return std::string("MODEL");
    };
    const ov::AnyMap import_time{{kPerfCount, false}};
    auto props = merge_import_properties({}, import_time, {});
    pair_disabled_profiling(props, import_time, model_type);
    const auto exported = make_exported_properties(props, model_type);
    const auto next_import = merge_import_properties(exported, {}, {});
    ASSERT_EQ(next_import.count(kPerfCount), 1u);
    EXPECT_FALSE(next_import.at(kPerfCount).as<bool>());

    // a NO which was not given on this import is left alone
    ov::AnyMap saved_only{{kPerfCount, false}};
    pair_disabled_profiling(saved_only, {}, model_type);
    EXPECT_EQ(saved_only.count(kProfilingType), 0u);
}

TEST(ImportPropertiesTest, PluginDefaultsAreTakenOnceAndUnsupportedOnesAreLeftOut) {
    const auto plugin = make_plugin([](const std::string& name) -> ov::Any {
        if (name == ov::intel_npu::turbo.name()) {
            return true;
        }
        OPENVINO_THROW("unsupported");
    });
    const auto defaults = get_plugin_defaults(plugin);
    ASSERT_EQ(defaults.size(), 1u);
    EXPECT_TRUE(defaults.at(ov::intel_npu::turbo.name()).as<bool>());
}

TEST(ImportPropertiesTest, CapturedProfilingTypeIsAString) {
    const auto plugin = make_plugin([](const std::string& name) -> ov::Any {
        if (name == kProfilingType) {
            return ov::intel_npu::ProfilingType::INFER;
        }
        OPENVINO_THROW("unsupported");
    });
    const auto defaults = get_plugin_defaults(plugin);
    ASSERT_EQ(defaults.count(kProfilingType), 1u);
    EXPECT_TRUE(defaults.at(kProfilingType).is<std::string>());
    EXPECT_EQ(defaults.at(kProfilingType).as<std::string>(), "INFER");
}

TEST(ImportPropertiesTest, SavedTopLevelOptionsDoNotReachTheSubmodels) {
    ov::AnyMap config{{ov::log::level.name(), "LOG_DEBUG"},
                      {ov::intel_npu::disable_idle_memory_prunning.name(), true},
                      {ov::intel_npu::compiler_type.name(), "PLUGIN"},
                      {kPerfCount, true}};
    std::unordered_map<std::string, ov::AnyMap> devices{{"NPU", config}};

    erase_top_level_properties(config);
    EXPECT_EQ(config.size(), 1u);
    EXPECT_EQ(config.count(kPerfCount), 1u);

    // recompilation keeps the compile settings, only the process-wide ones go
    erase_process_wide_properties(devices);
    EXPECT_EQ(devices.at("NPU").size(), 2u);
    EXPECT_EQ(devices.at("NPU").count(ov::intel_npu::compiler_type.name()), 1u);
    EXPECT_EQ(devices.at("NPU").count(kPerfCount), 1u);
}

TEST(ImportPropertiesTest, UnsupportedRuntimeOptionsAreDroppedFromTheImport) {
    const std::string turbo = ov::intel_npu::turbo.name();
    const std::string workload = ov::workload_type.name();
    const ov::AnyMap import_time{{turbo, true}, {workload, ov::WorkloadType::EFFICIENT}, {kPerfCount, true}};

    const auto plugin = std::make_shared<FakePlugin>([&](const std::string& name) -> ov::Any {
        if (name == turbo) {
            return false;
        }
        OPENVINO_THROW("unsupported");
    });
    const auto result = drop_unsupported_runtime_options(import_time, plugin);
    EXPECT_EQ(result.size(), 2u);
    EXPECT_EQ(result.count(turbo), 1u);
    EXPECT_EQ(result.count(workload), 0u);
    // only runtime support counts, as on the plugin's import path
    ASSERT_EQ(plugin->last_arguments.count(ov::intel_npu::compiler_type.name()), 1u);
    EXPECT_TRUE(plugin->last_arguments.at(ov::intel_npu::compiler_type.name()).empty());

    // the plugin is not asked about options which were not given
    const auto unused = make_plugin([](const std::string&) -> ov::Any {
        ADD_FAILURE() << "unexpected query";
        return {};
    });
    EXPECT_EQ(drop_unsupported_runtime_options({{kPerfCount, true}}, unused).size(), 1u);
}

TEST(ImportPropertiesTest, ImportFallbackHoldsOneModelAtATime) {
    int alive = 0;
    int most_alive = 0;
    const auto importer = [&](const ov::AnyMap& cfg) {
        if (cfg.count("NPU_TURBO") != 0) {
            OPENVINO_THROW("turbo is not supported");
        }
        most_alive = std::max(most_alive, ++alive);
        return std::shared_ptr<int>(new int(static_cast<int>(cfg.size())), [&](int* model) {
            --alive;
            delete model;
        });
    };
    // NPU_TURBO is probed last, so the accepted config has to be imported again
    const auto model = import_with_fallback(importer, {{kPerfCount, true}, {"NPU_TURBO", true}}, "NPU");
    ASSERT_NE(model, nullptr);
    EXPECT_EQ(*model, 1);
    EXPECT_EQ(most_alive, 1);
}

// A saved NPU_RUN_INFERENCES_SEQUENTIALLY which NPUW doesn't need can be refused like any option
TEST(ImportPropertiesTest, SequentialExecutionIsDroppedUnlessRequired) {
    const std::string sequential = "NPU_RUN_INFERENCES_SEQUENTIALLY";
    const auto importer = [&](const ov::AnyMap& cfg) {
        if (cfg.count(sequential) != 0) {
            OPENVINO_THROW("conflicts with the shared common queue");
        }
        return std::make_shared<ov::AnyMap>(cfg);
    };
    const ov::AnyMap saved{{sequential, "YES"}};

    ImportTracker not_required(false);
    EXPECT_EQ(import_with_fallback(importer, saved, "NPU", &not_required)->count(sequential), 0u);
    EXPECT_EQ(not_required.refused("NPU").count(sequential), 1u);

    ImportTracker required(true);
    EXPECT_THROW(import_with_fallback(importer, saved, "NPU", &required), ov::Exception);
}

TEST(ImportPropertiesTest, CompileTimeOptionsAreRemovedFromTheChildConfig) {
    ov::AnyMap config{{"NPU_TILES", 1}, {kPerfCount, true}};
    ov::npuw::import_props::erase_compile_time_properties(config, {"NPU_TILES", "NPU_PLATFORM"});
    EXPECT_EQ(config.size(), 1u);
    EXPECT_EQ(config.count(kPerfCount), 1u);
}

TEST(ImportPropertiesTest, PriorityIsReportedOnlyWhenADeviceReceivedIt) {
    ov::AnyMap props{{kPriority, ov::hint::Priority::HIGH}};
    drop_unapplied_runtime_options(props, {{"CPU", {}}, {"NPU", {{kPriority, "HIGH"}}}});
    EXPECT_EQ(props.count(kPriority), 1u);
    drop_unapplied_runtime_options(props, {{"CPU", {}}});
    EXPECT_EQ(props.count(kPriority), 0u);
}

TEST(ImportPropertiesTest, TurboAndWorkloadTypeAreNotKeptForCpuOnlyImports) {
    const std::string turbo = ov::intel_npu::turbo.name();
    const std::string workload = ov::workload_type.name();
    const ov::AnyMap given{{turbo, true}, {workload, "Efficient"}, {kPerfCount, true}};
    const std::unordered_map<std::string, ov::AnyMap> devices{{"NPU", given}, {"CPU", {{kPerfCount, true}}}};

    auto props = given;
    drop_unapplied_runtime_options(props, devices);
    EXPECT_EQ(props.size(), 3u);

    // only the CPU device imported a submodel
    ImportTracker tracker;
    tracker.record("CPU", {}, {});
    drop_unapplied_runtime_options(props, devices, tracker);
    EXPECT_EQ(props.size(), 1u);
    EXPECT_EQ(props.count(kPerfCount), 1u);

    // a CPU-only blob
    props = given;
    drop_unapplied_runtime_options(props, {{"CPU", {{kPerfCount, true}}}});
    EXPECT_EQ(props.size(), 1u);
}

TEST(ImportPropertiesTest, TypedPriorityAndWorkloadTypeAreStoredAsStrings) {
    const ov::AnyMap props{{kPriority, ov::hint::Priority::LOW},
                           {ov::workload_type.name(), ov::WorkloadType::EFFICIENT}};
    const auto storable = normalize_import_properties(props);
    for (const auto& [key, value] : storable) {
        EXPECT_TRUE(value.is<std::string>()) << key;
        // the existing STRING tag, nothing new in the serializer
        EXPECT_EQ(through_blob(value).as<std::string>(), value.as<std::string>()) << key;
    }
    EXPECT_EQ(through_blob(storable.at(kPriority)).as<ov::hint::Priority>(), ov::hint::Priority::LOW);
    EXPECT_EQ(through_blob(storable.at(ov::workload_type.name())).as<ov::WorkloadType>(), ov::WorkloadType::EFFICIENT);
}

TEST(ImportPropertiesTest, PriorityCountsOnlyOnDevicesWhichImportedASubmodel) {
    const std::unordered_map<std::string, ov::AnyMap> devices{{"NPU", {{kPriority, "HIGH"}}}, {"CPU", {}}};
    ImportTracker tracker;
    ov::AnyMap props{{kPriority, ov::hint::Priority::HIGH}};

    // nothing imported (nothing tracked): left to the check made before the imports
    drop_unapplied_runtime_options(props, devices, tracker);
    EXPECT_EQ(props.count(kPriority), 1u);

    // only the CPU device imported a submodel, the NPU entry is an unused one
    tracker.record("CPU", {}, {});
    drop_unapplied_runtime_options(props, devices, tracker);
    EXPECT_EQ(props.count(kPriority), 0u);

    // the NPU device imported one
    ov::AnyMap again{{kPriority, ov::hint::Priority::HIGH}};
    tracker.record("NPU", {{kPriority, "HIGH"}}, {{kPriority, "HIGH"}});
    drop_unapplied_runtime_options(again, devices, tracker);
    EXPECT_EQ(again.count(kPriority), 1u);
}

TEST(ImportPropertiesTest, MergeOverridesSavedKeepsCompileTimeValuesAndDropsSavedPriority) {
    const ov::AnyMap saved{{ov::hint::num_requests.name(), 1}, {"NPU_TILES", 1}, {kPriority, ov::hint::Priority::LOW}};
    const ov::AnyMap import_time{{ov::hint::num_requests.name(), 4},
                                 {"NPU_TILES", 2},
                                 {"NPUW_FOLD", "NO"},
                                 {"bad", NotSerializable{}}};
    const auto merged = merge_import_properties(saved, import_time, {"NPU_TILES"});
    EXPECT_EQ(merged.size(), 2u);
    EXPECT_EQ(merged.at(ov::hint::num_requests.name()).as<int>(), 4);
    EXPECT_EQ(merged.at("NPU_TILES").as<int>(), 1);
}

TEST(ImportPropertiesTest, CompileTimePropertiesComeFromThePluginOrAreEmpty) {
    const auto listed = make_plugin([](const std::string& name) -> ov::Any {
        EXPECT_EQ(name, ov::intel_npu::compile_time_properties.name());
        return std::vector<std::string>{"NPU_TILES", "NPU_COMPILATION_MODE_PARAMS"};
    });
    EXPECT_EQ(get_compile_time_properties(listed),
              (std::unordered_set<std::string>{"NPU_TILES", "NPU_COMPILATION_MODE_PARAMS"}));

    // a plugin which can't tell: nothing is excluded, the import must not fail
    const auto throwing = make_plugin([](const std::string&) -> ov::Any {
        OPENVINO_THROW("unsupported");
    });
    EXPECT_TRUE(get_compile_time_properties(throwing).empty());
}

TEST(ImportPropertiesTest, NormalizeKeepsSerializableConvertsToStringAndDropsTheRest) {
    const ov::AnyMap props{{"int", 3},
                           {kPriority, ov::hint::Priority::HIGH},
                           // not known to the serializer, but has a string form
                           {"mode", ov::hint::ExecutionMode::ACCURACY},
                           {"bad", NotSerializable{}}};
    const auto result = normalize_import_properties(props);
    EXPECT_EQ(result.size(), 3u);
    EXPECT_EQ(result.at("int").as<int>(), 3);
    // the serializer has no tag for the typed priority, so it is kept in its string form
    ASSERT_TRUE(result.at(kPriority).is<std::string>());
    EXPECT_EQ(result.at(kPriority).as<ov::hint::Priority>(), ov::hint::Priority::HIGH);
    ASSERT_TRUE(result.at("mode").is<std::string>());
    EXPECT_EQ(result.at("mode").as<std::string>(), "ACCURACY");
    EXPECT_EQ(result.count("bad"), 0u);
    // whatever is kept can be stored in a blob
    for (const auto& [key, value] : result) {
        EXPECT_NO_THROW(through_blob(value)) << key;
    }
}

TEST(ImportPropertiesTest, AsEnabledReadsBoolsAndStrings) {
    EXPECT_EQ(as_enabled(ov::Any(true)), std::optional<bool>(true));
    EXPECT_EQ(as_enabled(ov::Any(false)), std::optional<bool>(false));
    EXPECT_EQ(as_enabled(ov::Any(std::string("YES"))), std::optional<bool>(true));
    EXPECT_EQ(as_enabled(ov::Any(std::string("NO"))), std::optional<bool>(false));
    EXPECT_EQ(as_enabled(ov::Any(NotSerializable{})), std::nullopt);
}

TEST(ImportPropertiesTest, ProfilingWithoutItsTypeIsDropped) {
    // "off" is dropped too: replaying it would switch off the counters a Core default of YES gave
    // the blobs which were imported without it before
    ov::AnyMap off{{kPerfCount, std::string("NO")}};
    drop_unpaired_profiling(off);
    EXPECT_EQ(off.count(kPerfCount), 0u);

    ov::AnyMap unreadable{{kPerfCount, NotSerializable{}}};
    drop_unpaired_profiling(unreadable);
    EXPECT_EQ(unreadable.count(kPerfCount), 0u);

    ov::AnyMap legacy{{kPerfCount, std::string("YES")}};
    drop_unpaired_profiling(legacy);
    EXPECT_EQ(legacy.count(kPerfCount), 0u);

    // with its profiling type: kept
    ov::AnyMap paired{{kPerfCount, true}, {kProfilingType, std::string("MODEL")}};
    drop_unpaired_profiling(paired);
    EXPECT_EQ(paired.size(), 2u);

    ov::AnyMap none{{"other", 1}};
    drop_unpaired_profiling(none);
    EXPECT_EQ(none.size(), 1u);
}

TEST(ImportPropertiesTest, DeviceQuerySkipsDevicesWhichCantBeQueried) {
    int calls = 0;
    const auto result = query_devices_for_import({"NPU", "FOO", "CPU", "NPU"}, [&](const std::string& device) {
        if (device == "FOO") {
            OPENVINO_THROW("no such device");
        }
        // the first result is kept for a repeated device
        return std::unordered_map<std::string, ov::AnyMap>{{device, {{"call", ++calls}}}};
    });
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result.count("FOO"), 0u);
    EXPECT_EQ(result.at("NPU").at("call").as<int>(), 1);
    EXPECT_EQ(result.count("CPU"), 1u);
}

TEST(ImportPropertiesTest, ImportFallsBackToTheLegacyConfigOnlyWhenSomethingCanBeDropped) {
    const ov::AnyMap forwarded{{kPerfCount, true}, {"NPU_RUN_INFERENCES_SEQUENTIALLY", "YES"}};

    // the device accepts the forwarded properties: a single attempt
    int attempts = 0;
    EXPECT_EQ(import_with_fallback(
                  [&](const ov::AnyMap& cfg) {
                      ++attempts;
                      return static_cast<int>(cfg.size());
                  },
                  forwarded,
                  "NPU"),
              2);
    EXPECT_EQ(attempts, 1);

    // the device refuses them: retry with the NPUW-only config
    attempts = 0;
    ov::AnyMap retried;
    EXPECT_EQ(import_with_fallback(
                  [&](const ov::AnyMap& cfg) {
                      ++attempts;
                      if (cfg.count(kPerfCount) != 0) {
                          OPENVINO_THROW("option is not supported");
                      }
                      retried = cfg;
                      return 7;
                  },
                  forwarded,
                  "NPU"),
              7);
    // the full config, the legacy one, PERF_COUNT on top of it, then the legacy one again as the
    // probe failed and the model was released for it
    EXPECT_EQ(attempts, 4);
    ASSERT_EQ(retried.size(), 1u);
    EXPECT_EQ(retried.count("NPU_RUN_INFERENCES_SEQUENTIALLY"), 1u);

    // nothing to drop (or an unrelated failure): the original error is reported, no retry
    attempts = 0;
    EXPECT_THROW(import_with_fallback(
                     [&](const ov::AnyMap&) -> int {
                         ++attempts;
                         OPENVINO_THROW("corrupted blob");
                     },
                     ov::AnyMap{{"NPU_RUN_INFERENCES_SEQUENTIALLY", "YES"}},
                     "NPU"),
                 ov::Exception);
    EXPECT_EQ(attempts, 1);

    // a failure which persists without the forwarded properties is reported as well
    attempts = 0;
    EXPECT_THROW(import_with_fallback(
                     [&](const ov::AnyMap&) -> int {
                         ++attempts;
                         OPENVINO_THROW("corrupted blob");
                     },
                     forwarded,
                     "NPU"),
                 ov::Exception);
    EXPECT_EQ(attempts, 2);
}

TEST(ImportPropertiesTest, ImportFallbackKeepsThePropertiesTheDeviceAccepts) {
    const ov::AnyMap forwarded{{kPerfCount, true},
                               {kProfilingType, std::string("INFER")},
                               {kPriority, std::string("HIGH")},
                               {"NPU_TURBO", true},
                               {"NPU_RUN_INFERENCES_SEQUENTIALLY", "YES"}};
    const auto keys = [](const ov::AnyMap& props) {
        std::set<std::string> result;
        for (const auto& entry : props) {
            result.insert(entry.first);
        }
        return result;
    };

    // one refused property doesn't take the valid ones with it
    ImportTracker tracker;
    const auto imported = import_with_fallback(
        [](const ov::AnyMap& cfg) {
            if (cfg.count("NPU_TURBO") != 0) {
                OPENVINO_THROW("turbo is not supported");
            }
            return cfg;
        },
        forwarded,
        "NPU",
        &tracker);
    EXPECT_EQ(keys(imported),
              (std::set<std::string>{kPerfCount, kProfilingType, kPriority, "NPU_RUN_INFERENCES_SEQUENTIALLY"}));
    EXPECT_EQ(tracker.outcomes().at("NPU").dropped, (std::unordered_set<std::string>{"NPU_TURBO"}));

    // PERF_COUNT and its profiling type are given together or not at all
    const auto without_pair = import_with_fallback(
        [](const ov::AnyMap& cfg) {
            if (cfg.count(kProfilingType) != 0) {
                OPENVINO_THROW("profiling type is not supported");
            }
            return cfg;
        },
        forwarded,
        "NPU");
    EXPECT_EQ(keys(without_pair), (std::set<std::string>{kPriority, "NPU_TURBO", "NPU_RUN_INFERENCES_SEQUENTIALLY"}));

    // everything but the legacy config is refused
    const auto legacy_only = import_with_fallback(
        [](const ov::AnyMap& cfg) {
            if (cfg.size() > 1) {
                OPENVINO_THROW("refused");
            }
            return cfg;
        },
        forwarded,
        "NPU");
    EXPECT_EQ(keys(legacy_only), (std::set<std::string>{"NPU_RUN_INFERENCES_SEQUENTIALLY"}));
}

TEST(ImportPropertiesTest, ARefusalIsNotAskedAgainOnTheSameDevice) {
    const ov::AnyMap forwarded{{kPerfCount, true},
                               {kProfilingType, std::string("MODEL")},
                               {"NPU_TURBO", true},
                               {"NPU_RUN_INFERENCES_SEQUENTIALLY", "YES"}};
    int attempts = 0;
    const auto importer = [&](const ov::AnyMap& cfg) {
        ++attempts;
        if (cfg.count("NPU_TURBO") != 0) {
            OPENVINO_THROW("turbo is not supported");
        }
        return cfg;
    };

    ImportTracker tracker;
    // the first submodel finds the refusal out: full, legacy, one group each
    EXPECT_EQ(import_with_fallback(importer, forwarded, "NPU", &tracker).count("NPU_TURBO"), 0u);
    EXPECT_EQ(attempts, 4);

    // the next one on the device imports once, without it
    attempts = 0;
    const auto second = import_with_fallback(importer, forwarded, "NPU", &tracker);
    EXPECT_EQ(attempts, 1);
    EXPECT_EQ(second.size(), 3u);
    EXPECT_EQ(second.count(kPerfCount), 1u);

    // another device still has to find it out for itself
    attempts = 0;
    import_with_fallback(importer, forwarded, "NPU.1", &tracker);
    EXPECT_EQ(attempts, 4);
}

TEST(ImportPropertiesTest, PluginDefaultIsReportedForTheRuntimeOnlyOptions) {
    EXPECT_TRUE(reports_plugin_default(ov::intel_npu::turbo.name()));
    EXPECT_TRUE(reports_plugin_default(ov::workload_type.name()));
    EXPECT_TRUE(reports_plugin_default(ov::intel_npu::profiling_type.name()));
    EXPECT_FALSE(reports_plugin_default(ov::enable_profiling.name()));
}

TEST(ImportPropertiesTest, ExportedPropertiesCarryTheProfilingTypeAndStoreTypedValuesAsStrings) {
    const ov::AnyMap props{{kPerfCount, true}, {kPriority, ov::hint::Priority::LOW}};

    // the type comes from the provider (the submodels), not from the Core's current default
    const auto exported = make_exported_properties(props, [] {
        return std::string("INFER");
    });
    ASSERT_EQ(exported.count(kProfilingType), 1u);
    EXPECT_EQ(exported.at(kProfilingType).as<std::string>(), "INFER");
    EXPECT_TRUE(exported.at(kPriority).is<std::string>());
}

TEST(ImportPropertiesTest, TypedValuesGivenAtCompileTimeAreStoredAsStrings) {
    const ov::AnyMap props{{kProfilingType, ov::intel_npu::ProfilingType::INFER},
                           {ov::hint::execution_mode.name(), ov::hint::ExecutionMode::PERFORMANCE},
                           {kPerfCount, true}};
    const auto exported = make_exported_properties(props, [] {
        return std::string("MODEL");
    });
    // a type which is given already isn't replaced
    EXPECT_EQ(exported.at(kProfilingType).as<std::string>(), "INFER");
    EXPECT_TRUE(exported.at(ov::hint::execution_mode.name()).is<std::string>());
    for (const auto& entry : exported) {
        EXPECT_NO_THROW(ov::npuw::s11n::anyToString(entry.second)) << entry.first;
    }
}

TEST(ImportPropertiesTest, TrackerRecordsWhatEachImportGot) {
    const ov::AnyMap requested{{kPerfCount, true}, {"NPU_RUN_INFERENCES_SEQUENTIALLY", "YES"}};
    const auto legacy = legacy_child_import_config(requested);

    ImportTracker tracker;
    import_with_fallback(
        [](const ov::AnyMap&) {
            return 1;
        },
        requested,
        "NPU",
        &tracker);
    auto outcomes = tracker.outcomes();
    EXPECT_EQ(outcomes.at("NPU").kept.size(), 2u);
    EXPECT_TRUE(outcomes.at("NPU").dropped.empty());

    // refused: the properties which the legacy config doesn't have are noted as dropped
    ImportTracker refused;
    import_with_fallback(
        [&](const ov::AnyMap& cfg) {
            if (cfg.count(kPerfCount) != 0) {
                OPENVINO_THROW("option is not supported");
            }
            return 2;
        },
        requested,
        "NPU",
        &refused);
    outcomes = refused.outcomes();
    EXPECT_EQ(outcomes.at("NPU").dropped, (std::unordered_set<std::string>{kPerfCount}));
    EXPECT_EQ(outcomes.at("NPU").kept, (std::unordered_set<std::string>{"NPU_RUN_INFERENCES_SEQUENTIALLY"}));

    // a failed import (nothing to retry with) records nothing
    ImportTracker failed;
    EXPECT_THROW(import_with_fallback(
                     [](const ov::AnyMap&) -> int {
                         OPENVINO_THROW("corrupted blob");
                     },
                     legacy,
                     "NPU",
                     &failed),
                 ov::Exception);
    EXPECT_TRUE(failed.outcomes().empty());
}

TEST(ImportPropertiesTest, RefusedPropertiesAreNotReportedOrSaved) {
    // PERF_COUNT is valid but was lost together with the priority the device refused
    ov::AnyMap props{{kPerfCount, true}, {kPriority, "HIGH"}, {"unrelated", 1}};
    std::unordered_map<std::string, ov::AnyMap> devices{{"NPU", {{kPerfCount, true}, {kPriority, "HIGH"}}},
                                                        {"CPU", {}}};
    ImportTracker tracker;
    const ov::AnyMap requested{{kPerfCount, true}, {kPriority, "HIGH"}, {"NPU_RUN_INFERENCES_SEQUENTIALLY", "YES"}};
    tracker.record("NPU", requested, legacy_child_import_config(requested));

    drop_refused_properties(props, devices, tracker);
    EXPECT_EQ(props.count(kPerfCount), 0u);
    EXPECT_EQ(props.count(kPriority), 0u);
    EXPECT_EQ(props.count("unrelated"), 1u);
    EXPECT_TRUE(devices.at("NPU").empty());
}

TEST(ImportPropertiesTest, ADeviceWithoutImportedSubmodelsDoesNotKeepARefusedProperty) {
    ov::AnyMap props{{kPerfCount, true}};
    std::unordered_map<std::string, ov::AnyMap> devices{{"NPU", {{kPerfCount, true}}}, {"CPU", {{kPerfCount, true}}}};
    ImportTracker tracker;
    const ov::AnyMap requested{{kPerfCount, true}};
    tracker.record("NPU", requested, {});

    drop_refused_properties(props, devices, tracker);
    EXPECT_EQ(props.count(kPerfCount), 0u);
    EXPECT_EQ(devices.at("NPU").count(kPerfCount), 0u);
}

TEST(ImportPropertiesTest, PropertyAPartOfTheSubmodelsGotIsKept) {
    ov::AnyMap props{{kPerfCount, true}};
    std::unordered_map<std::string, ov::AnyMap> devices{{"NPU", {{kPerfCount, true}}}, {"NPU.1", {{kPerfCount, true}}}};
    ImportTracker tracker;
    const ov::AnyMap requested{{kPerfCount, true}};
    // on NPU one submodel fell back and another one got it, on NPU.1 all of them fell back
    tracker.record("NPU", requested, {});
    tracker.record("NPU", requested, requested);
    tracker.record("NPU.1", requested, {});

    drop_refused_properties(props, devices, tracker);
    EXPECT_EQ(devices.at("NPU").count(kPerfCount), 1u);
    EXPECT_EQ(devices.at("NPU.1").count(kPerfCount), 0u);
    // some device still has it
    EXPECT_EQ(props.count(kPerfCount), 1u);

    // nothing is touched when no import fell back
    ImportTracker clean;
    clean.record("NPU", requested, requested);
    drop_refused_properties(props, devices, clean);
    EXPECT_EQ(props.count(kPerfCount), 1u);
}

}  // namespace

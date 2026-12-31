// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin.hpp"

#include <algorithm>
#include <fstream>
#include <numeric>
#include <optional>
#include <string_view>

#include "blob_format_importers.hpp"
#include "compiled_model.hpp"
#include "hsm_format/batch_size_section.hpp"
#include "hsm_format/compiler_schedules_pack_info_section.hpp"
#include "hsm_format/compiler_schedules_sections.hpp"
#include "hsm_format/compiler_version_section.hpp"
#include "intel_npu/common/compiler_adapter_factory.hpp"
#include "intel_npu/common/device_helpers.hpp"
#include "intel_npu/common/icompiler_adapter.hpp"
#include "intel_npu/common/igraph.hpp"
#include "intel_npu/common/itt.hpp"
#include "intel_npu/config/npuw.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/utils/utils.hpp"
#include "intel_npu/utils/vcl/vcl_api.hpp"
#include "npuw/compiled_model.hpp"
#include "npuw/gqa_compiled_model.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/file_util.hpp"
#include "plugin_property_manager.hpp"
#include "remote_context.hpp"
#include "transformations.hpp"

namespace {
using namespace intel_npu;

constexpr std::string_view NPU_PLUGIN_LIB_NAME = "openvino_intel_npu_plugin";
constexpr std::string_view NO_BACKEND_MESSAGE = "No backend registered during model import";
constexpr std::string_view NPUW_MODEL_IMPORTED_MESSAGE = "Finished importing the NPUW compiled model";
constexpr std::string_view FAILED_IMPORT_MODEL_PREFACE = "Could not import the model: ";
constexpr std::string_view IMPORT_MODEL_UNEXPECTED_FAILURE_MESSAGE = "Unexpected exception while importing the model";

/**
 * @brief Reads the tile count ("t=<n>") out of a compiler compatibility descriptor.
 * @return The tile count, or 0 if the descriptor has none.
 */
size_t get_tile_count(std::string_view descriptor) {
    size_t position = 0;
    while (position < descriptor.size()) {
        const size_t end = std::min(descriptor.find(';', position), descriptor.size());
        const std::string_view attribute = descriptor.substr(position, end - position);
        if (attribute.substr(0, 2) == "t=") {
            try {
                return std::stoul(std::string(attribute.substr(2)));
            } catch (const std::exception&) {
                return 0;
            }
        }
        position = end + 1;
    }
    return 0;
}

/**
 * @brief Orders the graphs compiled for the device variants of a compilation target by preference: the ones using the
 * most tiles first. Graphs whose tile count is unknown keep their relative order, after the others.
 * @details A schedule compiled for N tiles needs a device with at least N tiles. Since import picks the first
 * schedule variant the device supports, the device runs the schedule using the most tiles it has.
 */
void order_graphs_by_preference(std::vector<std::shared_ptr<IGraph>>& graphs) {
    if (graphs.size() < 2) {
        return;
    }

    const auto tile_count = [](const std::shared_ptr<IGraph>& graph) {
        const std::optional<std::string_view> descriptor = graph->get_compatibility_descriptor();
        return descriptor.has_value() ? get_tile_count(descriptor.value()) : 0;
    };
    std::stable_sort(graphs.begin(), graphs.end(), [&tile_count](const auto& lhs, const auto& rhs) {
        return tile_count(lhs) > tile_count(rhs);
    });
}

void register_compiler_schedules(HSMSectionsRegistry& registry, std::vector<std::shared_ptr<IGraph>>& graphs) {
    std::vector<SectionID> priorityQueue;
    std::map<SectionID, SectionID> mainToInits;

    order_graphs_by_preference(graphs);

    for (const auto& graph : graphs) {
        OPENVINO_ASSERT(graph, "Cannot register the schedules of a null graph");
        std::optional<SectionID> mainScheduleId, initSchedulesId;

        switch (graph->get_kind()) {
        case GraphKind::Weightful:
            priorityQueue.push_back(registry.register_section(std::make_shared<ELFMainScheduleSection>(graph)));
            break;
        case GraphKind::Weightless:
            mainScheduleId = registry.register_section(std::make_shared<ELFMainScheduleSection>(graph));
            initSchedulesId = registry.register_section(std::make_shared<ELFInitSchedulesSection>(graph));

            priorityQueue.push_back(mainScheduleId.value());
            mainToInits.emplace(mainScheduleId.value(), initSchedulesId.value());
            break;
        case GraphKind::Dynamic:
            priorityQueue.push_back(registry.register_section(std::make_shared<DynamicScheduleSection>(graph)));
            break;
        default:
            OPENVINO_THROW("Unknown graph type");
        }
    }

    // This section is redundant if we got a single main schedule
    if (priorityQueue.size() > 1) {
        registry.register_section(
            std::make_shared<CompilerSchedulesPackInfoSection>(std::move(priorityQueue), std::move(mainToInits)));
    }
}

/**
 * @brief Just checks if there is any "WeightlessCacheAttribute" present in the model. In the negative case, an
 * error is thrown. The weights separation flow in its current state cannot work without this attribuite.
 */
void check_weightless_cache_attribute_occurrence(const std::shared_ptr<const ov::Model>& model) {
    if (!model) {
        return;
    }

    for (const auto& ov_node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::v0::Constant>(ov_node)) {
            continue;
        }

        if (auto it = ov_node->get_rt_info().find(ov::WeightlessCacheAttribute::get_type_info_static());
            it != ov_node->get_rt_info().end()) {
            return;
        }
    }

    OPENVINO_THROW("No \"WeightlessCacheAttribute\" has been found in any of the model's Constant nodes. This "
                   "attribute is required for running the \"weights separation\" flow.");
}

std::shared_ptr<ov::ICompiledModel> import_model_npuw(std::istream& stream,
                                                      ov::AnyMap& properties,
                                                      std::shared_ptr<const ov::IPlugin> pluginSO) {
    if (ov::npuw::ICompiledModel::is_npuw_blob(stream)) {
        const auto use_npuw_it = properties.find(ov::intel_npu::use_npuw.name());
        const bool npuw_enabled = use_npuw_it == properties.end() || use_npuw_it->second.as<bool>();
        OPENVINO_ASSERT(npuw_enabled, "The blob was exported via NPUW, but NPU_USE_NPUW is disabled.");
        return ov::npuw::ICompiledModel::import_model(stream, pluginSO, properties);
    }

    // Drop NPUW properties if there are any
    for (auto it = properties.begin(); it != properties.end();) {
        if (it->first.find("NPUW") != it->first.npos) {
            it = properties.erase(it);
        } else {
            ++it;
        }
    }
    return nullptr;
}

void register_options(const ov::SoPtr<intel_npu::IEngineBackend>& backend, intel_npu::OptionsDesc& options) {
    options.reset();

#define REGISTER_OPTION(OPT_TYPE) \
    do {                          \
        options.add<OPT_TYPE>();  \
    } while (0)

    REGISTER_OPTION(LOG_LEVEL);
    REGISTER_OPTION(COMPILE_LOG_LEVEL);
    REGISTER_OPTION(CACHE_DIR);
    REGISTER_OPTION(CACHE_MODE);
    REGISTER_OPTION(COMPILED_BLOB);
    REGISTER_OPTION(DEVICE_ID);
    REGISTER_OPTION(NUM_STREAMS);
    REGISTER_OPTION(PERF_COUNT);
    REGISTER_OPTION(LOADED_FROM_CACHE);
    REGISTER_OPTION(COMPILATION_NUM_THREADS);
    REGISTER_OPTION(PERFORMANCE_HINT);
    REGISTER_OPTION(EXECUTION_MODE_HINT);
    REGISTER_OPTION(PERFORMANCE_HINT_NUM_REQUESTS);
    REGISTER_OPTION(INFERENCE_PRECISION_HINT);
    REGISTER_OPTION(COMPILATION_MODE_PARAMS);
    REGISTER_OPTION(DMA_ENGINES);
    REGISTER_OPTION(TILES);
    REGISTER_OPTION(COMPILATION_MODE);
    REGISTER_OPTION(COMPILER_TYPE);
    REGISTER_OPTION(COMPILER_VERSION);
    REGISTER_OPTION(PLATFORM);
    REGISTER_OPTION(COMPILATION_TARGET);
    REGISTER_OPTION(CREATE_EXECUTOR);
    REGISTER_OPTION(DYNAMIC_SHAPE_TO_STATIC);
    REGISTER_OPTION(PROFILING_TYPE);
    REGISTER_OPTION(BACKEND_COMPILATION_PARAMS);
    REGISTER_OPTION(BATCH_MODE);
    REGISTER_OPTION(BYPASS_UMD_CACHING);
    REGISTER_OPTION(DEFER_WEIGHTS_LOAD);
    REGISTER_OPTION(WEIGHTS_PATH);
    REGISTER_OPTION(RUN_INFERENCES_SEQUENTIALLY);
    REGISTER_OPTION(COMPILER_DYNAMIC_QUANTIZATION);
    REGISTER_OPTION(QDQ_OPTIMIZATION);
    REGISTER_OPTION(QDQ_OPTIMIZATION_AGGRESSIVE);
    REGISTER_OPTION(STEPPING);
    REGISTER_OPTION(DISABLE_VERSION_CHECK);
    REGISTER_OPTION(EXPORT_RAW_BLOB);
    REGISTER_OPTION(IMPORT_RAW_BLOB);
    REGISTER_OPTION(ALLOW_BYTECODE);
    REGISTER_OPTION(BATCH_COMPILER_MODE_SETTINGS);
    REGISTER_OPTION(TURBO);
    REGISTER_OPTION(ENABLE_WEIGHTLESS);
    REGISTER_OPTION(SEPARATE_WEIGHTS_VERSION);
    REGISTER_OPTION(WS_COMPILE_CALL_NUMBER);
    REGISTER_OPTION(MODEL_SERIALIZER_VERSION);
    REGISTER_OPTION(ENABLE_STRIDES_FOR);
    REGISTER_OPTION(SHARED_COMMON_QUEUE);
    REGISTER_OPTION(CACHE_ENCRYPTION_CALLBACKS);
    REGISTER_OPTION(MODEL_PTR);
    REGISTER_OPTION(DISABLE_IDLE_MEMORY_PRUNING);

    if (backend) {
        // Options registered only if drivers is present and supports the corresponding extension
        REGISTER_OPTION(MODEL_PRIORITY);

        if (backend->isCommandQueueExtSupported()) {
            REGISTER_OPTION(WORKLOAD_TYPE);
        }

        if (backend->isCommandQueueQosExtSupported()) {
            REGISTER_OPTION(QOS);
        }
    }

    // NPUW properties are requested by OV Core during caching and
    // have no effect on the NPU plugin. But we still need to enable
    // those for OV Core to query. Note: do this last to not filter
    // them out. register npuw caching properties
    for_each_exposed_npuw_option([&](auto tag) {
        using Opt = typename decltype(tag)::type;
        REGISTER_OPTION(Opt);
    });
}

}  // namespace

namespace intel_npu {

Plugin::Plugin() : _logger("NPUPlugin", Logger::global().level()) {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "Plugin::Plugin");
    set_device_name("NPU");

    std::shared_ptr<OptionsDesc> options = std::make_shared<OptionsDesc>();

    // parse env_variables to get LOG_LEVEL if needed
    options->add<LOG_LEVEL>();
    std::shared_ptr<Config> config = std::make_shared<Config>(options);
    config->parseEnvVars();
    Logger::global().setLevel(config->get<LOG_LEVEL>());
    _logger.setLevel(config->get<LOG_LEVEL>());

    OV_ITT_TASK_CHAIN(PLUGIN, itt::domains::NPUPlugin, "Plugin::Plugin", "GetBackend");
    // backend registry shall be created after configs are updated
    _backendsRegistry = std::make_unique<BackendsRegistry>();
    _backend = _backendsRegistry->getEngineBackend();
    const auto optionSupportCache = std::make_shared<OptionSupportCache>();
    _compilerAdapterFactory =
        std::make_shared<const CompilerAdapterFactory>(_backend, vcl_functions_provider(), optionSupportCache);

    register_options(_backend, *options);
    if (_backend) {
        OV_ITT_TASK_NEXT(PLUGIN, "RegisterBackendOptions");
        _backend->registerOptions(*options);
    }

    /// Init and register properties
    OV_ITT_TASK_NEXT(PLUGIN, "RegisterProperties");
    _compilerOptionSupportHelper = std::make_shared<CompilerOptionSupportHelper>(_compilerAdapterFactory);
    _propertiesManager = std::make_unique<PluginPropertyManager>(options,
                                                                 _backend,
                                                                 _compilerOptionSupportHelper,
                                                                 _compilerAdapterFactory,
                                                                 _logger);
}

VCLFunctionTableProvider Plugin::vcl_functions_provider() const {
    return [this] {
        std::lock_guard<std::mutex> lock(_vclLoaderMutex);
        if (_vclLoadFailure) {
            std::rethrow_exception(_vclLoadFailure);
        }
        if (!_vclLoader) {
            try {
                _vclLoader = std::make_shared<VCLLoader>();
            } catch (...) {
                _vclLoadFailure = std::current_exception();
                throw;
            }
        }
        return _vclLoader->sharedFunctions();
    };
}

void Plugin::set_property(const ov::AnyMap& properties) {
    if (properties.empty()) {
        return;
    }
    if (const auto logLevel = properties.find(ov::log::level.name()); logLevel != properties.end()) {
        _logger.setLevel(logLevel->second.as<ov::log::Level>());
    }
    _propertiesManager->setProperty(properties);
}

ov::Any Plugin::get_property(const std::string& name, const ov::AnyMap& arguments) const {
    return _propertiesManager->getProperty(name, arguments);
}

bool Plugin::is_property_supported(const std::string& name, const ov::AnyMap& arguments) const {
    return _propertiesManager->isPropertySupported(name, arguments);
}

void Plugin::update_global_properties(const ov::AnyMap& properties) const {
    const auto logLevel = properties.find(ov::log::level.name());
    const auto disableIdleMemoryPruning = properties.find(ov::intel_npu::disable_idle_memory_prunning.name());
    if (logLevel == properties.end() && disableIdleMemoryPruning == properties.end()) {
        return;
    }

    if (logLevel != properties.end()) {
        _logger.setLevel(logLevel->second.as<ov::log::Level>());
        Logger::global().setLevel(logLevel->second.as<ov::log::Level>());
        if (_backend != nullptr) {
            _backend->updateInfo({{ov::log::level.name(), logLevel->second}});
        }
    }

    if (disableIdleMemoryPruning != properties.end()) {
        _propertiesManager->setProperty(
            {{ov::intel_npu::disable_idle_memory_prunning.name(), disableIdleMemoryPruning->second}});
    }
}

std::shared_ptr<ov::ICompiledModel> Plugin::compile_model(const std::shared_ptr<const ov::Model>& model,
                                                          const ov::AnyMap& properties) const {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "Plugin::compile_model");
    update_global_properties(properties);

    // Before going any further: if
    // ... 1 - NPUW mode is activated
    // ... 2 - this request is NOT coming from NPUW,
    // activate the NPUW path
    auto useNpuwKey = ov::intel_npu::use_npuw.name();
    ov::AnyMap localProperties = properties;
    if (localProperties.count(useNpuwKey)) {
        if (localProperties.at(useNpuwKey).as<bool>() == true) {
            return ov::npuw::ICompiledModel::create(model->clone(), shared_from_this(), localProperties);
        } else {
            // NPUW is disabled, remove the key from the properties
            localProperties.erase(useNpuwKey);
        }
    } else if (ov::npuw::GQACompiledModel::supports(model)) {
        // Zero-config path: detect if the model suits the NPUW_GQA path
        _logger.info("Auto-detected NPUW_GQA path with no NPU_USE_NPUW set; routing through NPUW "
                     "automatically.");
        auto npuwProperties = localProperties;
        npuwProperties[useNpuwKey] = true;
        return ov::npuw::ICompiledModel::create(model->clone(), shared_from_this(), npuwProperties);
    }

    // Offline target-driven mode: resolves ov::compilation_target into NPU_PLATFORM before
    // platform/device resolution runs below (see utils::resolveCompilationTarget for the throw
    // conditions). A target set on the plugin is brought into this call's properties first, so it
    // takes the same path as one passed to compile_model. An empty target means no target.
    const auto compilationTarget = _propertiesManager->determineCompilationTarget(localProperties);
    const bool hasCompilationTarget = compilationTarget.has_value() && !compilationTarget->empty();
    if (compilationTarget.has_value()) {
        localProperties[ov::compilation_target.name()] = *compilationTarget;
    }
    utils::resolveCompilationTarget(localProperties);

    // DEVICE_ID can be passed both as an index and as a platform name.
    // Identify the right device object to be taken into account when the target compilation platform is determined
    std::string deviceId = _propertiesManager->determineDeviceId(localProperties);
    std::shared_ptr<IEngineDevice> device = utils::getDeviceById(_backend, deviceId);

    // Determine the final compilation target based on NPU_PLATFORM, determined device name (if any) and the list of
    // available devices (if any)
    const auto compilationPlatform =
        utils::getCompilationPlatform(_backend,
                                      _propertiesManager->determinePlatform(localProperties),
                                      device == nullptr ? std::move(deviceId) : device->getName());

    ov::intel_npu::CompilerType compilerType = _propertiesManager->determineCompilerType(localProperties);
    auto compiler = _compilerAdapterFactory->getCompiler(compilerType, compilationPlatform, hasCompilationTarget);

    localProperties[ov::intel_npu::compiler_type.name()] = compilerType;
    if (!compilationPlatform.empty()) {
        localProperties[ov::intel_npu::platform.name()] = compilationPlatform;
    }

    OV_ITT_TASK_CHAIN(PLUGIN_COMPILE_MODEL, itt::domains::NPUPlugin, "Plugin::compile_model", "fork_local_config");
    auto mergedConfigAndUnknownProperties =
        _propertiesManager->getMergedConfigAndUnknownProperties(localProperties, ConfigMergeMode::Compile);
    auto& localConfig = mergedConfigAndUnknownProperties.first;
    auto& unknownProperties = mergedConfigAndUnknownProperties.second;

    localConfig.update(ov::intel_npu::compiler_version.name(), compiler->get_version());

    // Resolve HostCompile before batching so the selected mode controls subsequent model and batch handling.
    if (should_use_host_compile_interpreter(model,
                                            compilerType,
                                            localConfig.has<COMPILATION_MODE>(),
                                            localConfig.get<DYNAMIC_SHAPE_TO_STATIC>())) {
        _logger.info(
            "NPU_COMPILATION_MODE not set; selecting 'HostCompile_Interpreter' "
            "for dynamic model (at least one input has a dynamic non-batch dimension, all input ranks static)");
        localConfig.update(ov::intel_npu::compilation_mode.name(), "HostCompile_Interpreter");
    }

    // Read the default or explicit compilation mode so automatic and user-selected HostCompile take the same path.
    // HostCompile dynamic models retain their dynamic dimensions for the VM runtime instead of plugin debatching.
    const bool useDynamicGraphForDynamicModel =
        model->is_dynamic() && compilerType == ov::intel_npu::CompilerType::PLUGIN &&
        localConfig.get<COMPILATION_MODE>().find("HostCompile_Interpreter") == 0;

    // Handle batch mode configuration
    std::optional<ov::Dimension> originalBatch = std::nullopt;
    std::shared_ptr<ov::Model> batchedModel;

    bool shouldHandleBatching = false;
    bool successfullyDebatched = false;

    auto updateBatchMode = [&](ov::intel_npu::BatchMode mode) {
        localConfig.update(ov::intel_npu::batch_mode.name(), mode);
    };

    const auto batchIsAvailable = [&]() {
        bool isSupported = false;
        try {
            isSupported =
                _compilerOptionSupportHelper->isOptionSupported(compilerType, ov::intel_npu::batch_mode.name());
        } catch (...) {
            isSupported = false;
        }

        return isSupported;
    }();

    if (batchIsAvailable) {
        if (!localConfig.has(ov::intel_npu::batch_mode.name())) {
            updateBatchMode(ov::intel_npu::BatchMode::AUTO);
        }

        if (useDynamicGraphForDynamicModel) {
            // Preserve the dynamic model for HostCompile by skipping plugin-side batching.
            _logger.info("HostCompile compilation bypasses plugin-side batch handling.");
            updateBatchMode(ov::intel_npu::BatchMode::COMPILER);
        } else {
            // Handle models with variables (states)
            if (!model->get_variables().empty()) {
                if (localConfig.get<BATCH_MODE>() == ov::intel_npu::BatchMode::PLUGIN) {
                    OPENVINO_THROW("This model contains states, thus it is not supported when handling batching on "
                                   "the plugin");
                }
                updateBatchMode(ov::intel_npu::BatchMode::COMPILER);
            }
            shouldHandleBatching = true;
        }
    } else {
        // If the model contains states, it is not supported when handling batching on the plugin
        shouldHandleBatching = !useDynamicGraphForDynamicModel && model->get_variables().empty();
    }

    if (shouldHandleBatching) {
        std::optional<ov::intel_npu::BatchMode> batchMode = std::nullopt;
        if (batchIsAvailable) {
            batchMode = localConfig.get<BATCH_MODE>();
        }

        // Process batching
        std::tie(batchedModel, successfullyDebatched) =
            intel_npu::batch_helpers::handlePluginBatching(model, updateBatchMode, batchMode, originalBatch, _logger);
    }

    if (localConfig.has(ov::intel_npu::enable_strides_for.name())) {
        if (model->is_dynamic()) {
            OPENVINO_ASSERT(
                !intel_npu::batch_helpers::checkModelDynamicDims(model),
                "Dynamic shape tensors are not supported with the dynamic strides feature (ENABLE_STRIDES_FOR).");

            OPENVINO_ASSERT(useDynamicGraphForDynamicModel || successfullyDebatched || !batchIsAvailable ||
                                localConfig.get<BATCH_MODE>() != ov::intel_npu::BatchMode::COMPILER,
                            "Dynamic batching is not supported with the dynamic strides feature (ENABLE_STRIDES_FOR).");
        }
    }

    OV_ITT_TASK_NEXT(PLUGIN_COMPILE_MODEL, "compile");

    const bool isWeightlessSupported = [&]() {
        try {
            return _compilerOptionSupportHelper->isOptionSupported(compilerType, ov::enable_weightless.name());
        } catch (...) {
            return false;
        }
    }();

    if (isWeightlessSupported && !localConfig.get<CACHE_DIR>().empty()) {
        // If OV caching is enabled, then weights separation is performed only if the user opted for optimizing the
        // size of the binary object
        const bool cacheModeOptimizeSize = (localConfig.get<CACHE_MODE>() == ov::CacheMode::OPTIMIZE_SIZE);
        if (localConfig.get<ENABLE_WEIGHTLESS>() && !cacheModeOptimizeSize) {
            _logger.warning(
                "The cache mode was not set to \"optimize size\" but the \"ENABLE_WEIGHTLESS\" configuration option "
                "was set to true. Weights separation WILL NOT be performed in this case.");
        } else if (!localConfig.get<ENABLE_WEIGHTLESS>() && cacheModeOptimizeSize) {
            _logger.warning(
                "The cache mode was set to \"optimize size\" but the \"ENABLE_WEIGHTLESS\" configuration option "
                "was set to false. Weights separation WILL be performed in this case.");
        }

        localConfig.update(ov::enable_weightless.name(), cacheModeOptimizeSize ? "YES" : "NO");
    }

    // One graph per compilation target bundle, in the order of the bundles (a single graph without a compilation
    // target). The first one is given to the CompiledModel, whose config holds the first bundle. With several graphs,
    // the schedules of all of them are exported as schedule variants.
    std::vector<std::shared_ptr<intel_npu::IGraph>> graphs;

    AdapterDescriptor adapterDesc;
    // Bypass the adapter's internal cache if requested explicitly or if the OV cache is enabled
    adapterDesc.bypassCache = !localConfig.get<CACHE_DIR>().empty() || localConfig.get<BYPASS_UMD_CACHING>();
    // Request secure compilation if blob encryption is requested
    adapterDesc.secureCompile = localConfig.has(ov::cache_encryption_callbacks.name()) &&
                                localConfig.get<CACHE_ENCRYPTION_CALLBACKS>().encrypt != nullptr;

    auto compileWithConfig = [&](const std::shared_ptr<ov::Model>& modelToCompile, const Config& config) {
        if (!localConfig.get<ENABLE_WEIGHTLESS>()) {
            return compiler->compile(modelToCompile, config, adapterDesc);
        }

        check_weightless_cache_attribute_occurrence(model);
        return compiler->compileWS(modelToCompile, config, adapterDesc);
    };

    try {
        _logger.debug("performing compile");

        // Determine which model to use
        auto modelToCompile = successfullyDebatched ? std::move(batchedModel) : model->clone();

        const bool performanceHintSetByUser = localConfig.has(ov::hint::performance_mode.name());
        const bool shouldForceThroughput = successfullyDebatched && !performanceHintSetByUser;
        const bool shouldWarnAboutLatency = successfullyDebatched && performanceHintSetByUser &&
                                            localConfig.get<PERFORMANCE_HINT>() == ov::hint::PerformanceMode::LATENCY;
        const bool shouldDisablePerfCountForInferProfiling =
            localConfig.get<PROFILING_TYPE>() == ov::intel_npu::ProfilingType::INFER && localConfig.get<PERF_COUNT>();

        Config compilerConfig = localConfig;

        if (shouldDisablePerfCountForInferProfiling) {
            _logger.info(
                "%s=INFER: overriding compiler-only PERF_COUNT from YES to NO; runtime configuration remains unchanged",
                ov::intel_npu::profiling_type.name());
            compilerConfig.update(ov::enable_profiling.name(), false);
        }

        if (shouldWarnAboutLatency) {
            _logger.warning("PERFORMANCE_HINT is explicitly set to LATENCY mode, but batch dimension (N) is "
                            "detected in the model. The NPU Plugin will reshape the model to batch size 1 and "
                            "process each batch slice separately.");
            _logger.warning("For optimal performance with batched models, THROUGHPUT mode is highly recommended, "
                            "as LATENCY mode prevents parallel batch processing.");
            _logger.warning("If batch detection appears incorrect, verify that the input and output layouts are "
                            "configured properly.");
        }

        if (shouldForceThroughput) {
            _logger.info("Setting performance mode to THROUGHPUT for batched model compilation.");
            compilerConfig.update(ov::hint::performance_mode.name(), ov::hint::PerformanceMode::THROUGHPUT);
        }

        // The compiler's answer depends on the config the model is compiled with (e.g. a single bundle for
        // HostCompile or THROUGHPUT), so the bundles are resolved from the final one. The first bundle is merged
        // into the config of the returned CompiledModel too.
        std::vector<std::string> compilationTargetBundles;
        if (hasCompilationTarget) {
            compilationTargetBundles = compiler->resolve_compilation_target_bundles(compilerConfig);
            // An unknown target already throws inside the resolution; an empty answer means the compiler cannot
            // resolve targets at all, so compiling the platform as-is would silently skip its device variants.
            OPENVINO_ASSERT(!compilationTargetBundles.empty(),
                            "Cannot compile for ov::compilation_target '",
                            localConfig.get<COMPILATION_TARGET>(),
                            "': the loaded compiler does not support compilation targets. Update the NPU compiler "
                            "library, or use ov::intel_npu::platform for a single-blob compilation.");
            _logger.info("Merging compilation target bundle '%s' into config '%s'",
                         compilationTargetBundles.front().c_str(),
                         compilerConfig.toString().c_str());
            localConfig.mergeFromString(compilationTargetBundles.front());
        }

        // All bundles are compiled from the same model. The model serializer of the compiler adapter modifies the model
        // in place, but identically for every bundle (compatibility passes, runtime information), so it is not copied.
        if (compilationTargetBundles.empty()) {
            graphs.push_back(compileWithConfig(modelToCompile, compilerConfig));
        }

        // One schedule per device variant of the platform. A failure is fatal: a partial set would silently leave some
        // devices of the platform without a schedule.
        for (const std::string& bundle : compilationTargetBundles) {
            Config bundleConfig = compilerConfig;
            bundleConfig.mergeFromString(bundle);
            graphs.push_back(compileWithConfig(modelToCompile, bundleConfig));

            const std::optional<std::string_view> descriptor = graphs.back()->get_compatibility_descriptor();
            _logger.info("Compiled compilation target bundle '%s', compatibility descriptor: '%s'",
                         bundle.c_str(),
                         descriptor.has_value() ? std::string(*descriptor).c_str() : "<none>");
        }
    } catch (const std::exception& ex) {
        OPENVINO_THROW(ex.what());
    } catch (...) {
        _logger.error("Unexpected exception");
        OPENVINO_THROW("NPU plugin: got an unexpected exception from compiler");
    }

    HSMSectionsRegistry hsmSectionsRegistry;
    std::optional<int64_t> batch = std::nullopt;
    if (originalBatch.has_value() && successfullyDebatched) {
        batch = originalBatch.value().is_static() ? originalBatch.value().get_length() : utils::DYNAMIC_BATCH_SIZE;
        if (batch > 0 && graphs.front()->get_kind() != GraphKind::Dynamic) {
            // Initial batch setup for static cases
            for (const std::shared_ptr<IGraph>& graph : graphs) {
                graph->set_batch_size(batch.value());
            }
        }

        hsmSectionsRegistry.register_section(std::make_shared<BatchSizeSection>(batch.value()));
    }

    if (localConfig.has(CACHE_ENCRYPTION_CALLBACKS::key().data()) &&
        !localConfig.get<CACHE_ENCRYPTION_CALLBACKS>().encrypt) {
        _logger.warning("Encryption callbacks were provided for compiled model creation, but the encrypt "
                        "callback is null. Proceeding with unencrypted compilation; encrypted blob export "
                        "will be disabled.");
    }

    hsmSectionsRegistry.register_section(std::make_shared<CompilerVersionSection>(localConfig.get<COMPILER_VERSION>()));

    register_compiler_schedules(hsmSectionsRegistry, graphs);

    std::shared_ptr<ov::ICompiledModel> compiledModel;
    try {
        compiledModel = std::make_shared<CompiledModel>(model,
                                                        shared_from_this(),
                                                        device,
                                                        graphs.size() == 1 ? graphs.front() : nullptr,
                                                        std::move(hsmSectionsRegistry),
                                                        localConfig,
                                                        unknownProperties);
    } catch (const std::exception& ex) {
        OPENVINO_THROW(ex.what());
    } catch (...) {
        OPENVINO_THROW("Unexpected exception thrown upon attempting to create the \"CompiledModel\" object");
    }

    ++_compiledModelLoadCounter;
    OV_ITT_TASK_SKIP(PLUGIN_COMPILE_MODEL);

    return compiledModel;
}

std::shared_ptr<ov::ICompiledModel> Plugin::compile_model(const std::shared_ptr<const ov::Model>& model,
                                                          const ov::AnyMap& properties,
                                                          const ov::SoPtr<ov::IRemoteContext>& context) const {
    auto casted = std::dynamic_pointer_cast<RemoteContextImpl>(context._ptr);
    if (casted == nullptr) {
        OPENVINO_THROW("Invalid remote context type. Can't cast to ov::intel_npu::RemoteContext type");
    }

    return compile_model(model, properties);
}

ov::SoPtr<ov::IRemoteContext> Plugin::create_context(const ov::AnyMap& remoteProperties) const {
    return std::make_shared<RemoteContextImpl>(_backend, remoteProperties);
}

ov::SoPtr<ov::IRemoteContext> Plugin::get_default_context(const ov::AnyMap&) const {
    return std::make_shared<RemoteContextImpl>(_backend);
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(std::istream& stream, const ov::AnyMap& properties) const {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "Plugin::import_model(std::istream)");
    update_global_properties(properties);

    _logger.debug("Importing a compiled model from the given stream");

    if (properties.find(ov::hint::compiled_blob.name()) != properties.end()) {
        _logger.warning("ov::hint::compiled_blob is no longer supported for import_model(stream) API! Please use new "
                        "import_model(tensor) API instead.");
    }

    auto localProperties = properties;
    // NPUW properties from localProperties will be erased if import_model_npuw returns nullptr
    if (auto compiledModel = import_model_npuw(stream, localProperties, shared_from_this())) {
        _logger.debug(NPUW_MODEL_IMPORTED_MESSAGE.data());
        return compiledModel;
    }

    BlobSource blobSource(stream, _logger.level());
    try {
        return import_model(blobSource, localProperties);
    } catch (const std::exception& ex) {
        OPENVINO_THROW(FAILED_IMPORT_MODEL_PREFACE, ex.what());
    } catch (...) {
        OPENVINO_THROW(IMPORT_MODEL_UNEXPECTED_FAILURE_MESSAGE);
    }
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(const ov::Tensor& compiledBlob,
                                                         const ov::AnyMap& properties) const {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "Plugin::import_model(ov::Tensor)");
    update_global_properties(properties);

    _logger.debug("Importing a compiled model from the given tensor");

    // Need to create intermediate istream for NPUW
    ov::SharedStreamBuffer buffer{compiledBlob.data(), compiledBlob.get_byte_size()};
    std::istream stream{&buffer};

    auto localProperties = properties;
    // NPUW properties from localProperties will be erased if import_model_npuw returns nullptr
    if (auto compiledModel = import_model_npuw(stream, localProperties, shared_from_this())) {
        _logger.debug(NPUW_MODEL_IMPORTED_MESSAGE.data());
        return compiledModel;
    }

    BlobSource blobSource(compiledBlob, _logger.level());
    try {
        return import_model(blobSource, localProperties);
    } catch (const std::exception& ex) {
        OPENVINO_THROW(FAILED_IMPORT_MODEL_PREFACE, ex.what());
    } catch (...) {
        OPENVINO_THROW(IMPORT_MODEL_UNEXPECTED_FAILURE_MESSAGE);
    }
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(BlobSource& blobSource, ov::AnyMap& properties) const {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "Plugin::import_model(BlobSource)");
    _logger.trace("Importing a compiled model using a BlobSource object");

    OPENVINO_ASSERT(_backend != nullptr, NO_BACKEND_MESSAGE);

    OV_ITT_TASK_CHAIN(PLUGIN_PARSE_MODEL, itt::domains::NPUPlugin, "Plugin::import_model", "fork_local_config");
    auto [runtimeConfig, unknownProperties] =
        _propertiesManager->getMergedConfigAndUnknownProperties(properties, ConfigMergeMode::Import);

    std::unique_ptr<IBlobFormatImporter> blobFormatImporter = blob_format_importer_factory::create(
        blobSource,
        runtimeConfig.get<DISABLE_VERSION_CHECK>() ? true : runtimeConfig.get<IMPORT_RAW_BLOB>(),
        runtimeConfig.has<MODEL_PTR>() ? runtimeConfig.get<MODEL_PTR>().lock() : nullptr,
        _backend,
        _compilerOptionSupportHelper,
        runtimeConfig);

    std::shared_ptr<IEngineDevice> device = utils::getDeviceById(_backend, runtimeConfig.get<DEVICE_ID>());
    OPENVINO_ASSERT(device != nullptr, "Device not found.");

    if (!runtimeConfig.get<LOADED_FROM_CACHE>()) {
        _logger.warning("The usage of a compiled model can lead to undefined behavior. Please use OpenVINO IR instead");
    }

    const std::shared_ptr<IGraph> graph =
        blobFormatImporter->create_graph("net" + std::to_string(_compiledModelLoadCounter++),
                                         get_core(),
                                         vcl_functions_provider());

    return std::make_shared<CompiledModel>(blobFormatImporter->create_dummy_model(),
                                           shared_from_this(),
                                           device,
                                           graph,
                                           blobFormatImporter->get_hsm_sections_registry(),
                                           blobFormatImporter->get_config(),
                                           unknownProperties);
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(std::istream& stream,
                                                         const ov::SoPtr<ov::IRemoteContext>& context,
                                                         const ov::AnyMap& properties) const {
    auto casted = std::dynamic_pointer_cast<RemoteContextImpl>(context._ptr);
    OPENVINO_ASSERT(casted, "Invalid remote context type. Can't cast to ov::intel_npu::RemoteContext type");
    return import_model(stream, properties);
}

std::shared_ptr<ov::ICompiledModel> Plugin::import_model(const ov::Tensor& compiledBlob,
                                                         const ov::SoPtr<ov::IRemoteContext>& context,
                                                         const ov::AnyMap& properties) const {
    auto casted = std::dynamic_pointer_cast<RemoteContextImpl>(context._ptr);
    OPENVINO_ASSERT(casted, "Invalid remote context type. Can't cast to ov::intel_npu::RemoteContext type");
    return import_model(compiledBlob, properties);
}

ov::SupportedOpsMap Plugin::query_model(const std::shared_ptr<const ov::Model>& model,
                                        const ov::AnyMap& properties) const {
    OV_ITT_SCOPED_TASK(itt::domains::NPUPlugin, "Plugin::query_model");
    update_global_properties(properties);

    auto localProperties = properties;

    std::string deviceId = _propertiesManager->determineDeviceId(localProperties);
    std::shared_ptr<IEngineDevice> device = utils::getDeviceById(_backend, deviceId);

    const auto compilationPlatform =
        utils::getCompilationPlatform(_backend,
                                      _propertiesManager->determinePlatform(localProperties),
                                      device == nullptr ? std::move(deviceId) : device->getName());

    ov::intel_npu::CompilerType compilerType = _propertiesManager->determineCompilerType(localProperties);
    auto compiler = _compilerAdapterFactory->getCompiler(compilerType, compilationPlatform);

    localProperties[ov::intel_npu::compiler_type.name()] = compilerType;
    if (!compilationPlatform.empty()) {
        localProperties[ov::intel_npu::platform.name()] = compilationPlatform;
    }

    auto localConfig =
        _propertiesManager->getMergedConfigAndUnknownProperties(localProperties, ConfigMergeMode::Query).first;

    ov::SupportedOpsMap supportedOpsMap;
    try {
        supportedOpsMap = compiler->query(model->clone(), localConfig);
    } catch (const std::runtime_error& e) {
        OPENVINO_THROW(e.what());
    } catch (...) {
        OPENVINO_THROW("NPU query_model got unexpected error from compiler");
    }

    return supportedOpsMap;
}

std::atomic<int> Plugin::_compiledModelLoadCounter{1};

static const ov::Version version = {CI_BUILD_NUMBER, NPU_PLUGIN_LIB_NAME.data()};
OV_DEFINE_PLUGIN_CREATE_FUNCTION(Plugin, version)

// This plugin does not participate in device-name dispatch; export the probe as a stub.
OV_DEFINE_PLUGIN_ENUMERATE_STUB()

}  // namespace intel_npu

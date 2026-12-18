// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "compiled_model_property_manager.hpp"

#include <sstream>

#include "hsm_format/compiler_schedules_sections.hpp"
#include "hsm_format/encrypted_schedules_flag_section.hpp"
#include "hsm_format/runtime_requirements.hpp"
#include "intel_npu/common/device_helpers.hpp"
#include "intel_npu/config/options.hpp"
#include "metadata.hpp"

namespace intel_npu {

CompiledModelPropertyManager::CompiledModelPropertyManager(const Config& config,
                                                           const ov::AnyMap& properties,
                                                           const std::shared_ptr<IDevice>& device,
                                                           const std::shared_ptr<IGraph>& graph,
                                                           HSMSectionsRegistry& hsmSectionsRegistry,
                                                           std::mutex& hsmSectionsRegistryMutex,
                                                           Logger& logger)
    : _config(config),
      _device(device),
      _graph(graph),
      _hsmSectionsRegistry(hsmSectionsRegistry),
      _hsmSectionsRegistryMutex(hsmSectionsRegistryMutex),
      _logger(logger) {
    registerProperties();

    // Set the properties from the provided ov::AnyMap into the internal property descriptors
    for (const auto& property : properties) {
        const auto propertyDescriptorIt = _properties.find(property.first);
        OPENVINO_ASSERT(propertyDescriptorIt != _properties.end(), "Unsupported configuration key: ", property.first);
        OPENVINO_ASSERT(propertyDescriptorIt->second.isSupported(properties),
                        "Unsupported configuration key: ",
                        property.first);
        propertyDescriptorIt->second.set(property.second);
    }
}

void CompiledModelPropertyManager::setProperty(const ov::AnyMap& properties) {
    std::lock_guard<std::mutex> lock(_mutex);

    for (const auto& property : properties) {
        const auto propertyIt = _properties.find(property.first);
        OPENVINO_ASSERT(propertyIt != _properties.end(), "Unsupported configuration key: ", property.first);
        OPENVINO_ASSERT(propertyIt->second.mutability != ov::PropertyMutability::RO,
                        "READ-ONLY configuration key: ",
                        property.first);
        OPENVINO_ASSERT(propertyIt->second.isSupported(properties), "Unsupported configuration key: ", property.first);
    }

    for (const auto& property : properties) {
        const auto propertyIt = _properties.find(property.first);
        // This should never happen due to the previous check, fixing potential issue with missing property
        OPENVINO_ASSERT(propertyIt != _properties.end(), "Unsupported configuration key: ", property.first);
        propertyIt->second.set(property.second);
    }
}

ov::Any CompiledModelPropertyManager::getProperty(const std::string& name) const {
    std::lock_guard<std::mutex> lock(_mutex);

    const auto propertyIt = _properties.find(name);
    if (propertyIt != _properties.end()) {
        OPENVINO_ASSERT(propertyIt->second.isSupported(ov::AnyMap{}), "Unsupported configuration key: ", name);
        if (propertyIt->second.mutability == ov::PropertyMutability::WO) {
            _logger.warning("Trying to get WRITE-ONLY property: %s. Returning its empty value", name.c_str());
        }
        return propertyIt->second.get(ov::AnyMap{});
    }

    try {
        return _config.getInternal(name);
    } catch (...) {
        OPENVINO_THROW("Unsupported configuration key: ", name);
    }
}

Config CompiledModelPropertyManager::getConfig() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return _config;
}

Config CompiledModelPropertyManager::getConfigForExport() const {
    std::lock_guard<std::mutex> lock(_mutex);
    if (_config.get<EXPORT_RAW_BLOB>()) {
        checkRawBlobExportSupported();
    }
    return _config;
}

void CompiledModelPropertyManager::checkRawBlobExportSupported() const {
    OPENVINO_ASSERT(_graph != nullptr, "Missing graph");
    OPENVINO_ASSERT(_graph->get_blob_type() == BlobType::ELF,
                    "Cannot export a raw blob (",
                    ov::intel_npu::export_raw_blob.name(),
                    "): the compiled model does not contain an ELF blob.");
    OPENVINO_ASSERT(_graph->get_kind() == GraphKind::Weightful,
                    "Cannot export a raw blob (",
                    ov::intel_npu::export_raw_blob.name(),
                    "): the compiled model is a ",
                    to_string(_graph->get_kind()),
                    " one and requires an HSM container to be exported.");

    std::lock_guard<std::mutex> lock(_hsmSectionsRegistryMutex.get());
    OPENVINO_ASSERT(!_hsmSectionsRegistry.get().has_section_of_type(SectionTypeCode::BATCH_SIZE),
                    "Cannot export a raw blob (",
                    ov::intel_npu::export_raw_blob.name(),
                    "): the compiled model holds batch information that requires an HSM container to be exported.");

    OPENVINO_ASSERT(_hsmSectionsRegistry.get().count_sections_of_type(SectionTypeCode::ELF_MAIN_SCHEDULE) == 1,
                    "Cannot export a raw blob (",
                    ov::intel_npu::export_raw_blob.name(),
                    "): the HSM sections registry contains more than one ELF main schedule.");
    OPENVINO_ASSERT(!_hsmSectionsRegistry.get().has_section_of_type(SectionTypeCode::ELF_INIT_SCHEDULES),
                    "Cannot export a raw blob (",
                    ov::intel_npu::export_raw_blob.name(),
                    "): the HSM sections registry contains some ELF init schedules.");
    OPENVINO_ASSERT(!_hsmSectionsRegistry.get().has_section_of_type(SectionTypeCode::DYNAMIC_SCHEDULE),
                    "Cannot export a raw blob (",
                    ov::intel_npu::export_raw_blob.name(),
                    "): the HSM sections registry contains a dynamic schedule.");
}

void CompiledModelPropertyManager::registerProperties() {
    _properties.clear();

    const auto hasPropertyValue = [this](const std::string& property_name) {
        return _config.has(property_name);
    };

    const auto readOnlySetter = [](const ov::Any&) {
        OPENVINO_THROW("READ-ONLY configuration key");
    };

    const auto registerConfigProperty = [this,
                                         hasPropertyValue](const auto optionTag, bool isPublic, bool requireValue) {
        using OptionType = std::decay_t<decltype(optionTag)>;
        const auto propertyName = std::string(OptionType::key());
        const auto isSupported = [this, propertyName, hasPropertyValue, requireValue](const ov::AnyMap&) {
            return requireValue ? hasPropertyValue(propertyName) : _config.hasOpt(propertyName);
        };
        register_property(
            propertyName,
            isPublic,
            ov::PropertyMutability::RO,
            isSupported,
            [this](const ov::AnyMap&) {
                return _config.get<OptionType>();
            },
            [](const ov::Any&) {
                OPENVINO_THROW("READ-ONLY configuration key");
            });
    };

    registerConfigProperty(LOADED_FROM_CACHE{}, true, false);
    registerConfigProperty(LOG_LEVEL{}, true, false);
    registerConfigProperty(PERFORMANCE_HINT{}, true, false);
    registerConfigProperty(PERFORMANCE_HINT_NUM_REQUESTS{}, true, false);
    registerConfigProperty(NUM_STREAMS{}, true, false);

    registerConfigProperty(BACKEND_COMPILATION_PARAMS{}, true, true);
    registerConfigProperty(BATCH_COMPILER_MODE_SETTINGS{}, true, true);
    registerConfigProperty(BYPASS_UMD_CACHING{}, true, true);
    registerConfigProperty(CACHE_DIR{}, true, true);
    registerConfigProperty(CACHE_MODE{}, true, true);
    registerConfigProperty(COMPILATION_MODE{}, true, true);
    registerConfigProperty(COMPILATION_MODE_PARAMS{}, true, true);
    registerConfigProperty(COMPILATION_NUM_THREADS{}, true, true);
    registerConfigProperty(COMPILE_LOG_LEVEL{}, true, true);
    registerConfigProperty(COMPILER_DYNAMIC_QUANTIZATION{}, true, true);
    registerConfigProperty(COMPILER_TYPE{}, true, true);
    registerConfigProperty(COMPILER_VERSION{}, true, true);
    registerConfigProperty(DEFER_WEIGHTS_LOAD{}, true, true);
    registerConfigProperty(DISABLE_VERSION_CHECK{}, true, true);
    registerConfigProperty(DMA_ENGINES{}, true, true);
    registerConfigProperty(DYNAMIC_SHAPE_TO_STATIC{}, false, true);
    registerConfigProperty(ENABLE_STRIDES_FOR{}, true, true);
    registerConfigProperty(ENABLE_WEIGHTLESS{}, true, true);
    registerConfigProperty(IMPORT_RAW_BLOB{}, true, true);
    registerConfigProperty(PERF_COUNT{}, true, true);
    registerConfigProperty(PLATFORM{}, true, true);
    registerConfigProperty(PROFILING_TYPE{}, true, true);
    registerConfigProperty(QDQ_OPTIMIZATION{}, true, true);
    registerConfigProperty(QDQ_OPTIMIZATION_AGGRESSIVE{}, true, true);
    registerConfigProperty(RUN_INFERENCES_SEQUENTIALLY{}, true, true);
    registerConfigProperty(TILES{}, true, true);
    registerConfigProperty(TURBO{}, true, true);
    registerConfigProperty(SEPARATE_WEIGHTS_VERSION{}, true, true);
    registerConfigProperty(SHARED_COMMON_QUEUE{}, true, true);
    registerConfigProperty(WEIGHTS_PATH{}, true, true);

    registerConfigProperty(BATCH_MODE{}, false, false);

    // clang-format off
    // INFERENCE_PRECISION_HINT and EXECUTION_MODE_HINT are used by the compiler, but their values aren't guaranteed to
    // be correct if the user doesn't set it explicitly when compiling a model. Even if it is set when compiling a
    // model, importing the same model, it can again produce a wrong value.
    register_property(ov::hint::inference_precision.name(), _config.has<INFERENCE_PRECISION_HINT>(), ov::PropertyMutability::RO,
        [this](const ov::AnyMap&) {
            return _config.hasOpt(ov::hint::inference_precision.name());
        },
        [this](const ov::AnyMap&) {
            return _config.get<INFERENCE_PRECISION_HINT>();
        },
        [](const ov::Any&) {
            OPENVINO_THROW("READ-ONLY configuration key");
        }
    );
    register_property(
        ov::hint::execution_mode.name(),
        _config.has<EXECUTION_MODE_HINT>(),
        ov::PropertyMutability::RO,
        [this](const ov::AnyMap&) {
            return _config.hasOpt(ov::hint::execution_mode.name());
        },
        [this](const ov::AnyMap&) {
            return _config.get<EXECUTION_MODE_HINT>();
        },
        [](const ov::Any&) {
            OPENVINO_THROW("READ-ONLY configuration key");
        });

    register_property(
        ov::hint::model_priority.name(),
        true,
        ov::PropertyMutability::RW,
        [this](const ov::AnyMap&) {
            return _config.hasOpt(ov::hint::model_priority.name());
        },
        [this](const ov::AnyMap&) {
            return _config.get<MODEL_PRIORITY>();
        },
        [this](const ov::Any& value) {
            _config.update(ov::hint::model_priority.name(), value.as<std::string>());
            if (_graph != nullptr) {
                _graph->set_model_priority(value.as<ov::hint::Priority>());
            }
        });
    register_property(
        ov::workload_type.name(),
        true,
        ov::PropertyMutability::RW,
        [this](const ov::AnyMap&) {
            return _config.hasOpt(ov::workload_type.name());
        },
        [this](const ov::AnyMap&) {
            return _config.get<WORKLOAD_TYPE>();
        },
        [this](const ov::Any& value) {
            _config.update(ov::workload_type.name(), value.as<std::string>());
            if (_graph != nullptr) {
                _graph->set_workload_type(value.as<ov::WorkloadType>());
            }
        }
    );
    register_property(ov::intel_npu::export_raw_blob.name(), false, ov::PropertyMutability::RW,
        [this](const ov::AnyMap&) {
            return _config.hasOpt(ov::intel_npu::export_raw_blob.name());
        },
        [this](const ov::AnyMap&) {
            return _config.get<EXPORT_RAW_BLOB>();
        },
        [this](const ov::Any& value) {
            const bool enableRawBlobExport = value.as<bool>();
            if (enableRawBlobExport) {
                checkRawBlobExportSupported();
            }
            _config.update(ov::intel_npu::export_raw_blob.name(), enableRawBlobExport);
        }
    );
    register_property(ov::cache_encryption_callbacks.name(), true, ov::PropertyMutability::WO,
        [this](const ov::AnyMap&) {
            return _config.hasOpt(ov::cache_encryption_callbacks.name());
        },
        [](const ov::AnyMap&) -> ov::Any {
            return ov::Any{};
        },
        [this](const ov::Any& value) {
            _config.update(ov::cache_encryption_callbacks.name(), value);

            std::lock_guard<std::mutex> lock(_hsmSectionsRegistryMutex.get());
            syncEncryptionCallbacks(_hsmSectionsRegistry, _config);
        }
    );
    // QoS is not supported yet for dynamic graphs
    const auto isQosSupportedByGraph = [this] {
        return _graph == nullptr || _graph->get_kind() != GraphKind::Dynamic;
    };
    register_property(ov::qos.name(), true, ov::PropertyMutability::WO,
        [this, isQosSupportedByGraph](const ov::AnyMap&) {
            return _config.hasOpt(ov::qos.name()) && isQosSupportedByGraph();
        },
        [](const ov::AnyMap&) {
            return ov::Any{};
        },
        [this](const ov::Any& value) {
            _config.update(ov::qos.name(), value);
            if (_graph != nullptr) {
                _graph->set_qos(value.as<ov::QoS>());
            }
        }
    );

    // QOS_INFO is reported by the command queue the graph uses for execution, so a deferred graph initialization
    // (DEFER_WEIGHTS_LOAD or CREATE_EXECUTOR disabled) must be completed before querying it
    register_property(ov::qos_info.name(), true, ov::PropertyMutability::RO,
        [this, isQosSupportedByGraph](const ov::AnyMap&) {
            // The QOS option is registered only when the driver supports the command queue QoS extension
            return _config.hasOpt(ov::qos.name()) && _device != nullptr && isQosSupportedByGraph();
        },
        [this](const ov::AnyMap&) -> ov::Any {
            OPENVINO_ASSERT(_graph != nullptr, "QOS is not available because the graph was not created");
            if (!_graph->init_completed()) {
                _graph->initialize(_config);
            }
            return _graph->get_qos_info();
        },
        readOnlySetter
    );
    register_property(ov::hint::model.name(), true, ov::PropertyMutability::RO,
        [](const ov::AnyMap&) {
            return true;
        },
        [this](const ov::AnyMap&) -> ov::Any {
            std::shared_ptr<const ov::Model> model = _config.get<MODEL_PTR>().lock();
            return ov::Any(std::move(model));
        },
        readOnlySetter);
    register_property(
        ov::model_name.name(),
        true,
        ov::PropertyMutability::RO,
        [this](const ov::AnyMap&) {
            return _graph != nullptr;
        },
        [this](const ov::AnyMap&) {
            OPENVINO_ASSERT(_graph != nullptr, "Missing graph");
            return ov::Any(_graph->get_metadata().name);
        },
        readOnlySetter);
    register_property(
        ov::optimal_number_of_infer_requests.name(),
        true,
        ov::PropertyMutability::RO,
        [](const ov::AnyMap&) {
            return true;
        },
        [this](const ov::AnyMap&) {
            if (!_device) {
                return ov::Any(uint32_t{0});
            }
            return ov::Any(
                utils::getOptimalNumberOfInferRequestsInParallel(_device->getName(), _config.get<PERFORMANCE_HINT>()));
        },
        readOnlySetter);
    register_property(
        ov::execution_devices.name(),
        true,
        ov::PropertyMutability::RO,
        [](const ov::AnyMap&) {
            return true;
        },
        [this](const ov::AnyMap&) {
            return _device != nullptr ? decltype(ov::execution_devices)::value_type{"NPU.0"}
                                      : decltype(ov::execution_devices)::value_type{};
        },
        readOnlySetter);
    register_property(
        ov::supported_properties.name(),
        true,
        ov::PropertyMutability::RO,
        [](const ov::AnyMap&) {
            return true;
        },
        [this](const ov::AnyMap& arguments) {
            std::vector<ov::PropertyName> supportedProperties;
            for (const auto& property : _properties) {
                if (property.second.isPublic && property.second.isSupported(arguments)) {
                    supportedProperties.emplace_back(property.first, property.second.mutability);
                }
            }
            return ov::Any(supportedProperties);
        },
        readOnlySetter);
    register_property(
        ov::runtime_requirements.name(),
        true,
        ov::PropertyMutability::RO,
        [this](const ov::AnyMap&) {
            return _graph != nullptr && _graph->get_compatibility_descriptor().has_value();
        },
        [this](const ov::AnyMap&) {
            return ov::Any(buildRuntimeRequirements());
        },
        readOnlySetter);
    // clang-format on
}

std::string CompiledModelPropertyManager::buildRuntimeRequirements() const {
    // All the code needed to serialize the requirements is found inside "RuntimeRequirementsSection::encode".
    // Therefore, we'll build a RuntimeRequirementsSection and use it for convenience.
    std::shared_ptr<ISection> section;
    {
        std::lock_guard<std::mutex> lock(_hsmSectionsRegistryMutex.get());
        section = _hsmSectionsRegistry.get().build_runtime_requirements_section();
    }

    std::ostringstream result_stream;
    section->encode([&result_stream](ov::util::MemoryView data) {
        result_stream.write(reinterpret_cast<const char*>(data.data()), data.size());
        OPENVINO_ASSERT(result_stream, "Stream invalidated during runtime requirements encoding");
    });

    const std::string result = result_stream.str();
    _logger.debug("Runtime requirements string: %s length: %zu", result.data(), result.size());

    return result;
}

void syncEncryptionCallbacks(HSMSectionsRegistry& hsmSectionsRegistry, const Config& config) {
    std::function<std::string(const std::string&)> encryptionCallback = nullptr;
    if (config.has(CACHE_ENCRYPTION_CALLBACKS::key().data())) {
        encryptionCallback = config.get<CACHE_ENCRYPTION_CALLBACKS>().encrypt;
    }

    // First update the section within the registry
    const std::shared_ptr<ISection> section =
        hsmSectionsRegistry.retrieve_unique_section_of_type(SectionTypeCode::ENCRYPTED_SCHEDULES_FLAG);
    std::shared_ptr<EncryptedSchedulesFlagSection> casted_section;
    if (section) {
        casted_section = std::dynamic_pointer_cast<EncryptedSchedulesFlagSection>(section);
        OPENVINO_ASSERT(casted_section);

        casted_section->set_flag(encryptionCallback != nullptr);
    } else {
        // Although registering the section is not neccessary in the "false" case, we do so for the sake of
        // consistency. This allows blobs to be "diff-equal" in both unencrypted scenarios.
        hsmSectionsRegistry.register_section(
            std::make_shared<EncryptedSchedulesFlagSection>(encryptionCallback != nullptr));
    }

    // Then update the encryption callback within the compiler schedule section(s). There may be several variants of
    // the ELF schedules, e.g. one per device variant of the compilation target.
    if (hsmSectionsRegistry.has_section_of_type(SectionTypeCode::ELF_MAIN_SCHEDULE)) {
        for (const auto& section : hsmSectionsRegistry.retrieve_sections(SectionTypeCode::ELF_MAIN_SCHEDULE)) {
            auto elfMainScheduleSection = std::dynamic_pointer_cast<ELFMainScheduleSection>(section);
            OPENVINO_ASSERT(elfMainScheduleSection);
            elfMainScheduleSection->set_encryption_callback(encryptionCallback);
        }
        for (const auto& section : hsmSectionsRegistry.retrieve_sections(SectionTypeCode::ELF_INIT_SCHEDULES)) {
            auto initSchedulesSection = std::dynamic_pointer_cast<ELFInitSchedulesSection>(section);
            OPENVINO_ASSERT(initSchedulesSection);
            initSchedulesSection->set_encryption_callback(encryptionCallback);
        }
    } else {
        auto dynamicScheduleSection = std::dynamic_pointer_cast<DynamicScheduleSection>(
            hsmSectionsRegistry.retrieve_unique_section_of_type(SectionTypeCode::DYNAMIC_SCHEDULE));
        dynamicScheduleSection->set_encryption_callback(encryptionCallback);
    }
}

}  // namespace intel_npu

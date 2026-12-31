// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/common/compiler_adapter_factory.hpp"

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "compiler_impl.hpp"
#include "driver_compiler_adapter.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/vcl/vcl_api.hpp"
#include "openvino/core/except.hpp"
#include "openvino/runtime/properties.hpp"
#include "plugin_compiler_adapter.hpp"
#include "vcl_profiling_decoder.hpp"

namespace intel_npu {

namespace {

// The devices the compiler-in-plugin supports. PREFER_PLUGIN selects the driver compiler for the others.
// Temporary, until the compiler can tell which devices it supports.
bool isSupportedByPluginCompiler(const IDevice::DeviceProperties& deviceProperties) {
    constexpr uint32_t NPU_4000_DEVICE_ID = 0x643E;
    constexpr uint32_t NPU_5010_DEVICE_ID = 0xB03E;
    constexpr uint32_t NPU_5020_DEVICE_ID = 0xFD3E;
    constexpr uint32_t NPU_6010_DEVICE_ID = 0xD71D;

    switch (deviceProperties.deviceId) {
    case NPU_4000_DEVICE_ID:
    case NPU_5010_DEVICE_ID:
    case NPU_5020_DEVICE_ID:
    case NPU_6010_DEVICE_ID:
        return true;
    default:
        return false;
    }
}

}  // namespace

CompilerAdapterFactory::CompilerAdapterFactory(const ov::SoPtr<IEngineBackend>& engineBackend,
                                               const VCLFunctionTableProvider& vclFunctionsProvider,
                                               const std::shared_ptr<OptionSupportCache>& optionSupportCache)
    : _engineBackend(engineBackend),
      _vclFunctionsProvider(vclFunctionsProvider),
      _optionSupportCache(optionSupportCache) {}

std::unique_ptr<ICompilerAdapter> CompilerAdapterFactory::getCompiler(
    ov::intel_npu::CompilerType& compilerType,
    const std::optional<IDevice::DeviceProperties>& deviceProperties) const {
    if (compilerType == ov::intel_npu::CompilerType::PREFER_PLUGIN) {
        compilerType = resolvePreferPluginCompiler(deviceProperties);
    }

    if (compilerType == ov::intel_npu::CompilerType::PLUGIN) {
        return createPluginCompiler(deviceProperties, _engineBackend ? _engineBackend->getInitStructs() : nullptr);
    }

    if (compilerType == ov::intel_npu::CompilerType::DRIVER) {
        const auto device = _engineBackend ? _engineBackend->getDevice() : nullptr;
        if (device == nullptr) {
            OPENVINO_THROW("Could not find an NPU device. The driver compiler requires a valid device to be present in "
                           "the system.");
        }

        // The driver compiler compiles for the backend device, which has to be the requested one.
        if (deviceProperties.has_value() && device->getDeviceProperties().deviceId != deviceProperties->deviceId) {
            OPENVINO_THROW("Could not find a valid NPU device for the provided configuration.");
        }

        return std::make_unique<DriverCompilerAdapter>(_engineBackend->getInitStructs(), _optionSupportCache);
    }

    OPENVINO_THROW("Invalid NPU_COMPILER_TYPE");
}

std::unique_ptr<ICompilerAdapter> CompilerAdapterFactory::getCompilerForPlatform(
    ov::intel_npu::CompilerType& compilerType,
    std::string_view platform) const {
    // Only the compiler-in-plugin compiles without a device
    if (compilerType == ov::intel_npu::CompilerType::DRIVER) {
        OPENVINO_THROW("The driver compiler can only compile for the NPU device present in the system, not for the "
                       "platform \"",
                       platform,
                       "\". Use the compiler-in-plugin for offline compilation.");
    }
    Logger::global().debug("Creating the compiler-in-plugin without device data, for platform \"%s\"",
                           std::string(platform).c_str());
    return getCompiler(compilerType, std::nullopt);
}

std::unique_ptr<ICompilerAdapter> CompilerAdapterFactory::getCompilerForDescribedDevice(
    ov::intel_npu::CompilerType& compilerType,
    const IDevice::DeviceProperties& deviceProperties) const {
    decideCompilerTypeForDescribedDevice(compilerType, deviceProperties);
    if (compilerType != ov::intel_npu::CompilerType::PLUGIN) {
        OPENVINO_THROW("Invalid NPU_COMPILER_TYPE");
    }

    // A graph compiled for a described device is not loaded into the local driver: the adapter gets no Level Zero
    // structures, as when no driver is present
    return createPluginCompiler(deviceProperties, nullptr);
}

void CompilerAdapterFactory::decideCompilerType(ov::intel_npu::CompilerType& compilerType,
                                                const IDevice::DeviceProperties& deviceProperties) const {
    if (compilerType != ov::intel_npu::CompilerType::PREFER_PLUGIN) {
        return;
    }

    compilerType = resolvePreferPluginCompiler(deviceProperties);
}

void CompilerAdapterFactory::decideCompilerTypeForDescribedDevice(
    ov::intel_npu::CompilerType& compilerType,
    const IDevice::DeviceProperties& deviceProperties) const {
    if (compilerType == ov::intel_npu::CompilerType::DRIVER) {
        OPENVINO_THROW("The driver compiler can only compile for the NPU device present in the system, not for a "
                       "device given by ",
                       ov::compilation_device_descriptor.name(),
                       ". Use the compiler-in-plugin to compile for a described device.");
    }

    if (compilerType != ov::intel_npu::CompilerType::PREFER_PLUGIN) {
        return;
    }

    // An online compilation selects the driver compiler for these devices, so the compiler-in-plugin would not give
    // the same result
    if (!isSupportedByPluginCompiler(deviceProperties)) {
        OPENVINO_THROW("An online compilation for the device given by ",
                       ov::compilation_device_descriptor.name(),
                       " uses the driver compiler, which cannot compile for a described device. Set ",
                       ov::intel_npu::compiler_type.name(),
                       " to PLUGIN to compile with the compiler-in-plugin, as an online compilation with that setting "
                       "does.");
    }

    compilerType = ov::intel_npu::CompilerType::PLUGIN;
}

ov::intel_npu::CompilerType CompilerAdapterFactory::resolvePreferPluginCompiler(
    const std::optional<IDevice::DeviceProperties>& deviceProperties) const {
    const bool onlineCompilation = deviceProperties.has_value();

    if (onlineCompilation && !isSupportedByPluginCompiler(*deviceProperties)) {
        return ov::intel_npu::CompilerType::DRIVER;
    }

    std::shared_ptr<const VCLFunctionTable> functions;
    try {
        OPENVINO_ASSERT(_vclFunctionsProvider != nullptr,
                        "CompilerAdapterFactory requires a way to obtain the VCL entry points");
        functions = _vclFunctionsProvider();
        OPENVINO_ASSERT(functions != nullptr, "VCL function table provider returned no entry points");
    } catch (const std::exception& ex) {
        if (onlineCompilation) {
            return ov::intel_npu::CompilerType::DRIVER;
        }
        OPENVINO_THROW("Failed to load VCL function table for offline or cross compilation. Error: ", ex.what());
    }

    return ov::intel_npu::CompilerType::PLUGIN;
}

std::unique_ptr<ICompilerAdapter> CompilerAdapterFactory::createPluginCompiler(
    const std::optional<IDevice::DeviceProperties>& deviceProperties,
    const std::shared_ptr<ZeroInitStructsHolder>& zeroInitStructs) const {
    std::shared_ptr<const VCLFunctionTable> functions;
    std::shared_ptr<IVCLCompiler> compiler;
    try {
        OPENVINO_ASSERT(_vclFunctionsProvider != nullptr,
                        "CompilerAdapterFactory requires a way to obtain the VCL entry points");
        functions = _vclFunctionsProvider();
        compiler = std::make_shared<VCLCompilerImpl>(
            functions,
            deviceProperties,
            ScopedOptionSupportCache{_optionSupportCache,
                                     static_cast<OptionSupportCache::CacheKey>(ov::intel_npu::CompilerType::PLUGIN)});
    } catch (const std::exception& vclException) {
        OPENVINO_THROW("VCL compiler loading failed, aborting. Error: ", vclException.what());
    }

    std::shared_ptr<IProfilingDecoder> profilingDecoder;
    try {
        profilingDecoder = std::make_shared<VCLProfilingDecoder>(functions);
    } catch (const std::exception& ex) {
        Logger::global().warning("Failed to create the VCL profiling decoder for plugin compilation: %s", ex.what());
    }

    return std::make_unique<PluginCompilerAdapter>(zeroInitStructs, compiler, profilingDecoder);
}

}  // namespace intel_npu

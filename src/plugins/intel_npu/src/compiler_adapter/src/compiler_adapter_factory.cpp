// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/common/compiler_adapter_factory.hpp"

#include <exception>
#include <memory>
#include <optional>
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
CompilerAdapterFactory::CompilerAdapterFactory(const ov::SoPtr<IEngineBackend>& engineBackend,
                                               const VCLFunctionTableProvider& vclFunctionsProvider,
                                               const std::shared_ptr<OptionSupportCache>& optionSupportCache)
    : _engineBackend(engineBackend),
      _vclFunctionsProvider(vclFunctionsProvider),
      _optionSupportCache(optionSupportCache) {}

std::unique_ptr<ICompilerAdapter> CompilerAdapterFactory::getCompiler(
    ov::intel_npu::CompilerType& compilerType,
    std::string_view platform,
    const std::optional<IDevice::DeviceProperties>& targetDevice) const {
    // A described device replaces the backend device, which is then not looked at
    const auto device = (targetDevice.has_value() || !_engineBackend) ? nullptr : _engineBackend->getDevice();

    if (targetDevice.has_value()) {
        resolveTargetDeviceCompiler(compilerType, platform);
    } else if (compilerType == ov::intel_npu::CompilerType::PREFER_PLUGIN) {
        compilerType = resolvePreferPluginCompiler(device, platform);
    }

    if (compilerType == ov::intel_npu::CompilerType::PLUGIN) {
        std::shared_ptr<const VCLFunctionTable> functions;
        std::shared_ptr<IVCLCompiler> compiler;
        try {
            OPENVINO_ASSERT(_vclFunctionsProvider != nullptr,
                            "CompilerAdapterFactory requires a way to obtain the VCL entry points");
            functions = _vclFunctionsProvider();
            std::optional<IDevice::DeviceProperties> compilerDevice = targetDevice;
            const bool onlineCompilation = device && (platform.empty() || device->getName() == platform);
            if (onlineCompilation) {
                compilerDevice = device->getDeviceProperties();
            }
            compiler = std::make_shared<VCLCompilerImpl>(
                functions,
                compilerDevice,
                ScopedOptionSupportCache{
                    _optionSupportCache,
                    static_cast<OptionSupportCache::CacheKey>(ov::intel_npu::CompilerType::PLUGIN)});
        } catch (const std::exception& vclException) {
            OPENVINO_THROW("VCL compiler loading failed, aborting. Error: ", vclException.what());
        }

        std::shared_ptr<IProfilingDecoder> profilingDecoder;
        try {
            profilingDecoder = std::make_shared<VCLProfilingDecoder>(functions);
        } catch (const std::exception& ex) {
            Logger::global().warning("Failed to create the VCL profiling decoder for plugin compilation: %s",
                                     ex.what());
        }

        // A graph compiled for a described device is not loaded into the local driver: the adapter gets no Level Zero
        // structures, as when no driver is present
        const auto zeroInitStructs =
            (!targetDevice.has_value() && _engineBackend) ? _engineBackend->getInitStructs() : nullptr;
        return std::make_unique<PluginCompilerAdapter>(zeroInitStructs, compiler, profilingDecoder);
    }

    if (compilerType == ov::intel_npu::CompilerType::DRIVER) {
        if (device == nullptr) {
            OPENVINO_THROW("Could not find an NPU device. The driver compiler requires a valid device to be present in "
                           "the system.");
        }

        // It is required to check if the device is compatible with the provided platform, as the driver compiler
        // will be used.
        auto deviceName = device->getName();
        if (!platform.empty() && deviceName != platform && deviceName != "AUTO_DETECT") {
            OPENVINO_THROW("Could not find a valid NPU device for the provided configuration.");
        }

        return std::make_unique<DriverCompilerAdapter>(_engineBackend->getInitStructs(), _optionSupportCache);
    }

    OPENVINO_THROW("Invalid NPU_COMPILER_TYPE");
}

void CompilerAdapterFactory::decideCompilerType(ov::intel_npu::CompilerType& compilerType,
                                                const std::shared_ptr<intel_npu::IDevice>& device,
                                                std::string_view platform,
                                                const std::optional<IDevice::DeviceProperties>& targetDevice) const {
    if (targetDevice.has_value()) {
        resolveTargetDeviceCompiler(compilerType, platform);
        return;
    }

    if (compilerType != ov::intel_npu::CompilerType::PREFER_PLUGIN) {
        return;
    }

    compilerType = resolvePreferPluginCompiler(device, platform);
}

ov::intel_npu::CompilerType CompilerAdapterFactory::determineAppropriateCompilerTypeBasedOnPlatform(
    std::string_view platform) const {
    if (platform == ov::intel_npu::Platform::NPU4000 || platform == ov::intel_npu::Platform::NPU5010 ||
        platform == ov::intel_npu::Platform::NPU5020 || platform == ov::intel_npu::Platform::NPU6010) {
        return ov::intel_npu::CompilerType::PLUGIN;
    }

    return ov::intel_npu::CompilerType::DRIVER;
}

ov::intel_npu::CompilerType CompilerAdapterFactory::resolvePreferPluginCompiler(
    const std::shared_ptr<intel_npu::IDevice>& device,
    std::string_view platform) const {
    const bool onlineCompilation = device && (platform.empty() || device->getName() == platform);

    if (onlineCompilation &&
        determineAppropriateCompilerTypeBasedOnPlatform(platform) == ov::intel_npu::CompilerType::DRIVER) {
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

void CompilerAdapterFactory::resolveTargetDeviceCompiler(ov::intel_npu::CompilerType& compilerType,
                                                         std::string_view platform) const {
    OPENVINO_ASSERT(compilerType != ov::intel_npu::CompilerType::DRIVER,
                    ov::compilation_device_descriptor.name(),
                    " requires the compiler-in-plugin, but ",
                    ov::intel_npu::compiler_type.name(),
                    " is DRIVER. The driver compiler compiles only for the device present in the system.");

    if (compilerType != ov::intel_npu::CompilerType::PREFER_PLUGIN) {
        return;
    }

    // An online compilation resolves PREFER_PLUGIN to the driver compiler for these platforms, so the
    // compiler-in-plugin would not give the same result
    OPENVINO_ASSERT(
        determineAppropriateCompilerTypeBasedOnPlatform(platform) == ov::intel_npu::CompilerType::PLUGIN,
        "Online compilation for platform '",
        platform,
        "' uses the driver compiler, which cannot compile for ",
        ov::compilation_device_descriptor.name(),
        ". Set ",
        ov::intel_npu::compiler_type.name(),
        " to PLUGIN to compile with the compiler-in-plugin, as an online compilation with that setting does.");

    try {
        OPENVINO_ASSERT(_vclFunctionsProvider != nullptr,
                        "CompilerAdapterFactory requires a way to obtain the VCL entry points");
        OPENVINO_ASSERT(_vclFunctionsProvider() != nullptr, "VCL function table provider returned no entry points");
    } catch (const std::exception& ex) {
        OPENVINO_THROW("Failed to load VCL function table, which ",
                       ov::compilation_device_descriptor.name(),
                       " requires. Error: ",
                       ex.what());
    }

    compilerType = ov::intel_npu::CompilerType::PLUGIN;
}

}  // namespace intel_npu

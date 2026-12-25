// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include "intel_npu/common/icompiler_adapter.hpp"
#include "intel_npu/common/npu.hpp"
#include "intel_npu/common/option_support_cache.hpp"
#include "intel_npu/utils/vcl/vcl_function_table_provider.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"

namespace intel_npu {

/**
 * @brief Creates an adapter for the selected NPU compiler.
 *
 * A factory is bound to one backend and one VCL provider.
 *
 * Share one instance, for example through a `std::shared_ptr<const CompilerAdapterFactory>`, among requests that use
 * the same backend and provider.
 */
class CompilerAdapterFactory final {
public:
    /**
     * @brief Creates a factory for the given backend and VCL provider.
     *
     * Driver-only operations do not require a provider; a missing provider is rejected only if a VCL compiler is
     * actually needed.
     * @param engineBackend The backend that provides the device and Level Zero structures. May be empty for offline
     *        compilation with the compiler-in-plugin.
     * @param vclFunctionsProvider Supplies VCL entry points when a compiler-in-plugin is needed.
     * @param optionSupportCache Shared compiler option cache. Null disables caching.
     */
    CompilerAdapterFactory(const ov::SoPtr<IEngineBackend>& engineBackend,
                           const VCLFunctionTableProvider& vclFunctionsProvider,
                           const std::shared_ptr<OptionSupportCache>& optionSupportCache = nullptr);

    CompilerAdapterFactory(const CompilerAdapterFactory&) = delete;
    CompilerAdapterFactory& operator=(const CompilerAdapterFactory&) = delete;

    /**
     * @brief Creates the compiler adapter and writes the resolved type back to `compilerType`.
     *
     * The compiler-in-plugin receives `deviceProperties`, or a null device descriptor when there are none. The driver
     * compiler always compiles for the backend device, which must be the one `deviceProperties` describes, if given.
     *
     * With `deviceProperties`, PREFER_PLUGIN is resolved like in decideCompilerType(): resolution only loads the
     * function table, and if loading fails, the request falls back to DRIVER. Without them, PREFER_PLUGIN resolves to
     * PLUGIN, and a loading failure throws. A later compiler creation failure, or an explicit PLUGIN request failure,
     * throws without fallback.
     *
     * Only the function table load can fail permanently: a provider that caches its load failure, like the one of the
     * plugin, rethrows it on every later call. A compiler creation failure is never cached: every call creates a new
     * compiler, so a later call can succeed.
     *
     * @param[in,out] compilerType The requested compiler type on input; the type of the returned adapter on output
     *        (never PREFER_PLUGIN).
     * @param deviceProperties The properties of the device the model is compiled for, or nullopt for none.
     * @return The compiler adapter. Never null.
     * @throws ov::Exception if the requested compiler cannot be created, if the driver compiler is selected without a
     *         backend device matching `deviceProperties`, or if `compilerType` is invalid.
     */
    std::unique_ptr<ICompilerAdapter> getCompiler(
        ov::intel_npu::CompilerType& compilerType,
        const std::optional<IDevice::DeviceProperties>& deviceProperties) const;

    /**
     * @brief Creates the compiler-in-plugin for a platform, with no device data, and writes the resolved type back to
     * `compilerType`.
     *
     * Only the compiler-in-plugin can compile without a device: DRIVER is rejected, and PREFER_PLUGIN resolves to
     * PLUGIN. The platform reaches the compiler through the compilation config, not through this call.
     *
     * @param[in,out] compilerType The requested compiler type on input; PLUGIN on output.
     * @param platform The compilation target platform. May be empty.
     * @return The compiler adapter. Never null.
     * @throws ov::Exception if `compilerType` is DRIVER or invalid, or if the compiler-in-plugin cannot be created.
     */
    std::unique_ptr<ICompilerAdapter> getCompilerForPlatform(ov::intel_npu::CompilerType& compilerType,
                                                             std::string_view platform) const;

    /**
     * @brief Creates the compiler-in-plugin for a described device, see ov::compilation_device_descriptor, and writes
     * the resolved type back to `compilerType`.
     *
     * The compiler-in-plugin receives `deviceProperties` as its device descriptor, as getCompiler() hands them for
     * online compilation. The backend device is not looked at, and the adapter gets no Level Zero structures, so the
     * driver is not used even when present. The compiler type is resolved as in decideCompilerTypeForDescribedDevice().
     *
     * @param[in,out] compilerType The requested compiler type on input; PLUGIN on output.
     * @param deviceProperties The properties of the described device.
     * @return The compiler adapter. Never null.
     * @throws ov::Exception if `compilerType` cannot serve the described device or is invalid, or if the
     *         compiler-in-plugin cannot be created.
     */
    std::unique_ptr<ICompilerAdapter> getCompilerForDescribedDevice(
        ov::intel_npu::CompilerType& compilerType,
        const IDevice::DeviceProperties& deviceProperties) const;

    /** @brief Returns the shared compiler option cache, or null if caching is disabled. */
    std::shared_ptr<OptionSupportCache> getOptionSupportCache() const {
        return _optionSupportCache;
    }

    /**
     * @brief Resolves PREFER_PLUGIN to PLUGIN or DRIVER for a device. Any other `compilerType` is left unchanged.
     *
     * Meant for validating properties against the selected compiler type. Resolving PREFER_PLUGIN only loads the
     * function table; it does not verify that a compiler can be created. A function-table load failure falls back to
     * DRIVER. A device that only the driver compiler serves resolves to DRIVER without loading VCL.
     *
     * @param[in,out] compilerType The requested compiler type on input; the resolved type on output.
     * @param deviceProperties The properties of the device the model is compiled for.
     */
    void decideCompilerType(ov::intel_npu::CompilerType& compilerType,
                            const IDevice::DeviceProperties& deviceProperties) const;

    /**
     * @brief Resolves `compilerType` for a described device, see getCompilerForDescribedDevice(), without loading
     * anything.
     *
     * Only the compiler-in-plugin compiles for a described device. DRIVER is rejected, since the driver compiler
     * compiles only for the device present in the system. PREFER_PLUGIN resolves to PLUGIN, with no fallback to DRIVER,
     * and is rejected for a device that an online compilation serves with the driver compiler, as the result could not
     * match it. An explicit PLUGIN is accepted for any device. Any other `compilerType` is left unchanged.
     *
     * @param[in,out] compilerType The requested compiler type on input; the resolved type on output.
     * @param deviceProperties The properties of the described device.
     * @throws ov::Exception if `compilerType` is DRIVER, or PREFER_PLUGIN for a device the compiler-in-plugin does not
     *         serve online.
     */
    void decideCompilerTypeForDescribedDevice(ov::intel_npu::CompilerType& compilerType,
                                              const IDevice::DeviceProperties& deviceProperties) const;

    const std::vector<ov::intel_npu::CompilerType>& getKnownCompilerTypes() const {
        return _knownCompilerTypes;
    }

private:
    ov::intel_npu::CompilerType resolvePreferPluginCompiler(
        const std::optional<IDevice::DeviceProperties>& deviceProperties) const;

    std::unique_ptr<ICompilerAdapter> createPluginCompiler(
        const std::optional<IDevice::DeviceProperties>& deviceProperties,
        const std::shared_ptr<ZeroInitStructsHolder>& zeroInitStructs) const;

    ov::SoPtr<IEngineBackend> _engineBackend;
    VCLFunctionTableProvider _vclFunctionsProvider;
    std::shared_ptr<OptionSupportCache> _optionSupportCache;
    const std::vector<ov::intel_npu::CompilerType> _knownCompilerTypes = {ov::intel_npu::CompilerType::DRIVER,
                                                                          ov::intel_npu::CompilerType::PLUGIN};
};

}  // namespace intel_npu

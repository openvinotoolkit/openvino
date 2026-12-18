// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <level_zero/ze_api.h>
#include <ze_command_queue_npu_ext.h>
#include <ze_context_npu_ext.h>
#include <ze_driver_npu_ext.h>
#include <ze_graph_ext.h>
#include <ze_graph_profiling_ext.h>

#include <string_view>
#include <utility>

/**
 * @brief Table of Graph Extension functions pointers and function wrappers
 * @details Use original Graph Extension functions pointers from driver for function from within lower driver versions.
 * Use function wrappers for function from within higher driver versions in order to throw when loaded driver is older
 * than required
 */
struct ze_graph_dditable_ext_decorator final {
private:
    ze_graph_dditable_ext_t* const _impl;
    const uint32_t _driverExtVersion;

    ze_graph_dditable_ext_decorator(const ze_graph_dditable_ext_decorator&) = delete;
    ze_graph_dditable_ext_decorator(ze_graph_dditable_ext_decorator&&) = delete;

    ze_graph_dditable_ext_decorator& operator=(const ze_graph_dditable_ext_decorator&) = delete;
    ze_graph_dditable_ext_decorator& operator=(ze_graph_dditable_ext_decorator&&) = delete;

    void throwWhenUnsupported(std::string_view func, uint32_t since) {
        if (_driverExtVersion < since) {
            OPENVINO_THROW("Driver Graph extension function ",
                           func,
                           " is only available with version ",
                           ZE_MAJOR_VERSION(since),
                           ".",
                           ZE_MINOR_VERSION(since),
                           " or later");
        }
    }

public:
    ze_graph_dditable_ext_t* getImpl() {
        return _impl;
    }

    ze_graph_dditable_ext_decorator(ze_graph_dditable_ext_t* impl, uint32_t driverExtVersion)
        : _impl(impl),
          _driverExtVersion(driverExtVersion),
          // version 1.0
          pfnCreate(_impl->pfnCreate),
          pfnDestroy(_impl->pfnDestroy),
          pfnGetProperties(_impl->pfnGetProperties),
          pfnGetArgumentProperties(_impl->pfnGetArgumentProperties),
          pfnSetArgumentValue(_impl->pfnSetArgumentValue),
          pfnAppendGraphInitialize(_impl->pfnAppendGraphInitialize),
          pfnAppendGraphExecute(_impl->pfnAppendGraphExecute),
          pfnGetNativeBinary(_impl->pfnGetNativeBinary),
          pfnDeviceGetGraphProperties(_impl->pfnDeviceGetGraphProperties),
          // version 1.1
          pfnGraphGetArgumentMetadata(_impl->pfnGraphGetArgumentMetadata),
          pfnGetArgumentProperties2(_impl->pfnGetArgumentProperties2),
          // version 1.2
          pfnGetArgumentProperties3(_impl->pfnGetArgumentProperties3) {
        // version 1.3
        // wrappers replace pointers
    }
    ~ze_graph_dditable_ext_decorator() = default;

    inline uint32_t version() const {
        return _driverExtVersion;
    }

    // version 1.0
    ze_pfnGraphCreate_ext_t pfnCreate;
    ze_pfnGraphDestroy_ext_t pfnDestroy;
    ze_pfnGraphGetProperties_ext_t pfnGetProperties;
    ze_pfnGraphGetArgumentProperties_ext_t pfnGetArgumentProperties;
    ze_pfnGraphSetArgumentValue_ext_t pfnSetArgumentValue;
    ze_pfnAppendGraphInitialize_ext_t pfnAppendGraphInitialize;
    ze_pfnAppendGraphExecute_ext_t pfnAppendGraphExecute;
    ze_pfnGraphGetNativeBinary_ext_t pfnGetNativeBinary;
    ze_pfnDeviceGetGraphProperties_ext_t pfnDeviceGetGraphProperties;

    // version 1.1
    ze_pfnGraphGetArgumentMetadata_ext_t pfnGraphGetArgumentMetadata;
    ze_pfnGraphGetArgumentProperties_ext_2_t pfnGetArgumentProperties2;

    // version 1.2
    ze_pfnGraphGetArgumentProperties_ext_3_t pfnGetArgumentProperties3;

    // version 1.3
    ze_result_t ZE_APICALL pfnQueryNetworkCreate(ze_context_handle_t hContext,
                                                 ze_device_handle_t hDevice,
                                                 const ze_graph_desc_t* desc,
                                                 ze_graph_query_network_handle_t* phGraphQueryNetwork) {
        throwWhenUnsupported("pfnQueryNetworkCreate", ZE_GRAPH_EXT_VERSION_1_3);
        return _impl->pfnQueryNetworkCreate(hContext, hDevice, desc, phGraphQueryNetwork);
    }

    ze_result_t ZE_APICALL pfnQueryNetworkDestroy(ze_graph_query_network_handle_t hGraphQueryNetworkk) {
        throwWhenUnsupported("pfnQueryNetworkDestroy", ZE_GRAPH_EXT_VERSION_1_3);
        return _impl->pfnQueryNetworkDestroy(hGraphQueryNetworkk);
    }

    ze_result_t ZE_APICALL pfnQueryNetworkGetSupportedLayers(ze_graph_query_network_handle_t hGraphQueryNetwork,
                                                             size_t* pSize,
                                                             char* pSupportedLayers) {
        throwWhenUnsupported("pfnQueryNetworkGetSupportedLayers", ZE_GRAPH_EXT_VERSION_1_3);
        return _impl->pfnQueryNetworkGetSupportedLayers(hGraphQueryNetwork, pSize, pSupportedLayers);
    }

    // version 1.4
    ze_result_t ZE_APICALL pfnBuildLogGetString(ze_graph_handle_t hGraph, uint32_t* pSize, char* pBuildLog) {
        throwWhenUnsupported("pfnBuildLogGetString", ZE_GRAPH_EXT_VERSION_1_4);
        return _impl->pfnBuildLogGetString(hGraph, pSize, pBuildLog);
    }

    // version 1.5
    ze_result_t ZE_APICALL pfnCreate2(ze_context_handle_t hContext,
                                      ze_device_handle_t hDevice,
                                      const ze_graph_desc_2_t* desc,
                                      ze_graph_handle_t* phGraph) {
        throwWhenUnsupported("pfnCreate2", ZE_GRAPH_EXT_VERSION_1_5);
        return _impl->pfnCreate2(hContext, hDevice, desc, phGraph);
    }

    ze_result_t ZE_APICALL pfnQueryNetworkCreate2(ze_context_handle_t hContext,
                                                  ze_device_handle_t hDevice,
                                                  const ze_graph_desc_2_t* desc,
                                                  ze_graph_query_network_handle_t* phGraphQueryNetwork) {
        throwWhenUnsupported("pfnQueryNetworkCreate2", ZE_GRAPH_EXT_VERSION_1_5);
        return _impl->pfnQueryNetworkCreate2(hContext, hDevice, desc, phGraphQueryNetwork);
    }

    ze_result_t ZE_APICALL pfnQueryContextMemory(ze_context_handle_t hContext,
                                                 ze_graph_memory_query_type_t type,
                                                 ze_graph_memory_query_t* query) {
        throwWhenUnsupported("pfnQueryContextMemory", ZE_GRAPH_EXT_VERSION_1_5);
        return _impl->pfnQueryContextMemory(hContext, type, query);
    }

    // version 1.6
    ze_result_t ZE_APICALL pfnDeviceGetGraphProperties2(ze_device_handle_t hDevice,
                                                        ze_device_graph_properties_2_t* pDeviceGraphProperties) {
        throwWhenUnsupported("pfnDeviceGetGraphProperties2", ZE_GRAPH_EXT_VERSION_1_6);
        return _impl->pfnDeviceGetGraphProperties2(hDevice, pDeviceGraphProperties);
    }

    // version 1.7
    ze_result_t ZE_APICALL pfnGetNativeBinary2(ze_graph_handle_t hGraph,
                                               size_t* pSize,
                                               const uint8_t** pGraphNativeBinary) {
        throwWhenUnsupported("pfnGetNativeBinary2", ZE_GRAPH_EXT_VERSION_1_7);
        return _impl->pfnGetNativeBinary2(hGraph, pSize, pGraphNativeBinary);
    }

    // version 1.8
    ze_result_t ZE_APICALL pfnGetProperties2(ze_graph_handle_t hGraph, ze_graph_properties_2_t* pGraphProperties) {
        throwWhenUnsupported("ze_pfnGraphGetProperties_ext_2_t", ZE_GRAPH_EXT_VERSION_1_8);
        return _impl->pfnGetProperties2(hGraph, pGraphProperties);
    }

    ze_result_t ZE_APICALL pfnGraphInitialize(ze_graph_handle_t hGraph) {
        throwWhenUnsupported("ze_pfnGraphGetProperties_ext_2_t", ZE_GRAPH_EXT_VERSION_1_8);
        return _impl->pfnGraphInitialize(hGraph);
    }

    // version 1.11
    ze_result_t ZE_APICALL pfnCompilerGetSupportedOptions(ze_device_handle_t hDevice,
                                                          ze_npu_options_type_t type,
                                                          size_t* pSize,
                                                          char* pSupportedOptions) {
        throwWhenUnsupported("pfnCompilerGetSupportedOptions", ZE_GRAPH_EXT_VERSION_1_11);
        return _impl->pfnCompilerGetSupportedOptions(hDevice, type, pSize, pSupportedOptions);
    }

    ze_result_t ZE_APICALL pfnCompilerIsOptionSupported(ze_device_handle_t hDevice,
                                                        ze_npu_options_type_t type,
                                                        const char* pOption,
                                                        const char* pValue) {
        throwWhenUnsupported("pfnCompilerIsOptionSupported", ZE_GRAPH_EXT_VERSION_1_11);
        return _impl->pfnCompilerIsOptionSupported(hDevice, type, pOption, pValue);
    }

    // version 1.12
    ze_result_t ZE_APICALL pfnCreate3(ze_context_handle_t hContext,
                                      ze_device_handle_t hDevice,
                                      const ze_graph_desc_2_t* desc,
                                      ze_graph_handle_t* phGraph,
                                      ze_graph_build_log_handle_t* phGraphBuildLog) {
        throwWhenUnsupported("pfnCreate3", ZE_GRAPH_EXT_VERSION_1_12);
        return _impl->pfnCreate3(hContext, hDevice, desc, phGraph, phGraphBuildLog);
    }

    ze_result_t ZE_APICALL pfnGetProperties3(ze_graph_handle_t hGraph, ze_graph_properties_3_t* pGraphProperties) {
        throwWhenUnsupported("pfnGetProperties3", ZE_GRAPH_EXT_VERSION_1_12);
        return _impl->pfnGetProperties3(hGraph, pGraphProperties);
    }

    ze_result_t ZE_APICALL pfnBuildLogGetString2(ze_graph_build_log_handle_t hGraphBuildLog,
                                                 uint32_t* pSize,
                                                 char* pBuildLog) {
        throwWhenUnsupported("pfnBuildLogGetString2", ZE_GRAPH_EXT_VERSION_1_12);
        return _impl->pfnBuildLogGetString2(hGraphBuildLog, pSize, pBuildLog);
    }

    ze_result_t ZE_APICALL pfnBuildLogDestroy(ze_graph_build_log_handle_t hGraphBuildLog) {
        throwWhenUnsupported("pfnBuildLogDestroy", ZE_GRAPH_EXT_VERSION_1_12);
        return _impl->pfnBuildLogDestroy(hGraphBuildLog);
    }

    // version 1.15
    ze_result_t ZE_APICALL pfnSetArgumentValue2(ze_graph_handle_t hGraph, uint32_t argIndex, const void* pArgValue) {
        throwWhenUnsupported("pfnSetArgumentValue2", ZE_GRAPH_EXT_VERSION_1_15);
        return _impl->pfnSetArgumentValue2(hGraph, argIndex, pArgValue);
    }

    // version 1.16
    ze_result_t ZE_APICALL pfnEvict(ze_graph_handle_t hGraph) {
        throwWhenUnsupported("pfnEvict", ZE_GRAPH_EXT_VERSION_1_16);
        return _impl->pfnEvict(hGraph);
    }

    // version 1.20
    ze_result_t ZE_APICALL pfnGetArgumentProperties4(ze_graph_handle_t hGraph,
                                                     uint32_t argIndex,
                                                     ze_graph_argument_properties_4_t* pGraphArgumentProperties) {
        throwWhenUnsupported("pfnGetArgumentProperties4", ZE_GRAPH_EXT_VERSION_1_20);
        return _impl->pfnGetArgumentProperties4(hGraph, argIndex, pGraphArgumentProperties);
    }

    ze_result_t ZE_APICALL pfnGetArgumentNames(ze_graph_handle_t hGraph,
                                               uint32_t argIndex,
                                               ze_graph_argument_name_type_t nameType,
                                               size_t* pSize,
                                               char* pNames) {
        throwWhenUnsupported("pfnGetArgumentNames", ZE_GRAPH_EXT_VERSION_1_20);
        return _impl->pfnGetArgumentNames(hGraph, argIndex, nameType, pSize, pNames);
    }
};

/**
 * @brief Command Queue function wrappers
 * @details Use function wrappers for function from within higher driver versions in order to throw when loaded driver
 * is older than required
 */
struct ze_command_queue_npu_dditable_ext_decorator final {
private:
    ze_command_queue_npu_dditable_ext_t* const _impl;
    const uint32_t _commandQueueExtVersion;

    ze_command_queue_npu_dditable_ext_decorator(const ze_command_queue_npu_dditable_ext_decorator&) = delete;
    ze_command_queue_npu_dditable_ext_decorator(ze_command_queue_npu_dditable_ext_decorator&&) = delete;

    ze_command_queue_npu_dditable_ext_decorator& operator=(const ze_command_queue_npu_dditable_ext_decorator&) = delete;
    ze_command_queue_npu_dditable_ext_decorator& operator=(ze_command_queue_npu_dditable_ext_decorator&&) = delete;

    void throwWhenUnsupported(std::string_view func, uint32_t since) {
        if (_commandQueueExtVersion < since) {
            OPENVINO_THROW("Driver Command Queue extension function ",
                           func,
                           " is only available with version ",
                           ZE_MAJOR_VERSION(since),
                           ".",
                           ZE_MINOR_VERSION(since),
                           " or later");
        }
    }

public:
    ze_command_queue_npu_dditable_ext_decorator(ze_command_queue_npu_dditable_ext_t* impl,
                                                uint32_t commandQueueExtVersion)
        : _impl(impl),
          _commandQueueExtVersion(commandQueueExtVersion) {}
    ~ze_command_queue_npu_dditable_ext_decorator() = default;

    inline uint32_t version() const {
        return _commandQueueExtVersion;
    }

    // version 1.0
    ze_result_t ZE_APICALL pfnSetWorkloadType(ze_command_queue_handle_t hCommandQueue,
                                              ze_command_queue_workload_type_t workloadType) {
        throwWhenUnsupported("pfnSetWorkloadType", ZE_COMMAND_QUEUE_NPU_EXT_VERSION_1_0);
        return _impl->pfnSetWorkloadType(hCommandQueue, workloadType);
    }

    ze_command_queue_npu_dditable_ext_t* getImpl() {
        return _impl;
    }
};

/**
 * @brief Graph profiling functions
 * @details The profiling extension has only the version 1.0. If the driver does not have it, the table has the version
 * 0, and every function throws when it is called, instead of calling a null function pointer.
 */
struct ze_graph_profiling_dditable_ext_decorator final {
private:
    ze_graph_profiling_dditable_ext_t* const _impl;
    const uint32_t _profilingExtVersion;

    ze_graph_profiling_dditable_ext_decorator(const ze_graph_profiling_dditable_ext_decorator&) = delete;
    ze_graph_profiling_dditable_ext_decorator(ze_graph_profiling_dditable_ext_decorator&&) = delete;

    ze_graph_profiling_dditable_ext_decorator& operator=(const ze_graph_profiling_dditable_ext_decorator&) = delete;
    ze_graph_profiling_dditable_ext_decorator& operator=(ze_graph_profiling_dditable_ext_decorator&&) = delete;

    void throwWhenUnsupported(std::string_view func, uint32_t since) const {
        if (_impl == nullptr || _profilingExtVersion < since) {
            OPENVINO_THROW("Driver graph profiling extension function ",
                           func,
                           " is only available with version ",
                           ZE_MAJOR_VERSION(since),
                           ".",
                           ZE_MINOR_VERSION(since),
                           " or later");
        }
    }

public:
    /**
     * @param impl The table of the driver, null if the driver does not have the profiling extension.
     * @param profilingExtVersion The negotiated version of the extension, 0 if the driver does not have it.
     */
    ze_graph_profiling_dditable_ext_decorator(ze_graph_profiling_dditable_ext_t* impl, uint32_t profilingExtVersion)
        : _impl(impl),
          _profilingExtVersion(profilingExtVersion) {}
    ~ze_graph_profiling_dditable_ext_decorator() = default;

    inline uint32_t version() const {
        return _profilingExtVersion;
    }

    // version 1.0
    template <class... Args>
    ze_result_t pfnProfilingPoolCreate(Args&&... args) {
        throwWhenUnsupported("pfnProfilingPoolCreate", ZE_PROFILING_DATA_EXT_VERSION_1_0);
        return _impl->pfnProfilingPoolCreate(std::forward<Args>(args)...);
    }
    template <class... Args>
    ze_result_t pfnProfilingPoolDestroy(Args&&... args) {
        throwWhenUnsupported("pfnProfilingPoolDestroy", ZE_PROFILING_DATA_EXT_VERSION_1_0);
        return _impl->pfnProfilingPoolDestroy(std::forward<Args>(args)...);
    }
    template <class... Args>
    ze_result_t pfnProfilingQueryCreate(Args&&... args) {
        throwWhenUnsupported("pfnProfilingQueryCreate", ZE_PROFILING_DATA_EXT_VERSION_1_0);
        return _impl->pfnProfilingQueryCreate(std::forward<Args>(args)...);
    }
    template <class... Args>
    ze_result_t pfnProfilingQueryDestroy(Args&&... args) {
        throwWhenUnsupported("pfnProfilingQueryDestroy", ZE_PROFILING_DATA_EXT_VERSION_1_0);
        return _impl->pfnProfilingQueryDestroy(std::forward<Args>(args)...);
    }
    template <class... Args>
    ze_result_t pfnProfilingQueryGetData(Args&&... args) {
        throwWhenUnsupported("pfnProfilingQueryGetData", ZE_PROFILING_DATA_EXT_VERSION_1_0);
        return _impl->pfnProfilingQueryGetData(std::forward<Args>(args)...);
    }
    template <class... Args>
    ze_result_t pfnDeviceGetProfilingDataProperties(Args&&... args) {
        throwWhenUnsupported("pfnDeviceGetProfilingDataProperties", ZE_PROFILING_DATA_EXT_VERSION_1_0);
        return _impl->pfnDeviceGetProfilingDataProperties(std::forward<Args>(args)...);
    }
    template <class... Args>
    ze_result_t pfnProfilingLogGetString(Args&&... args) {
        throwWhenUnsupported("pfnProfilingLogGetString", ZE_PROFILING_DATA_EXT_VERSION_1_0);
        return _impl->pfnProfilingLogGetString(std::forward<Args>(args)...);
    }
};

/**
 * @brief Driver function pointers
 * @details Uses original driver function pointers for functions from lower driver versions.
 */
struct ze_driver_npu_dditable_ext_decorator final {
private:
    ze_driver_npu_dditable_ext_t* const _impl;
    const uint32_t _driverExtVersion;

    ze_driver_npu_dditable_ext_decorator(const ze_driver_npu_dditable_ext_decorator&) = delete;
    ze_driver_npu_dditable_ext_decorator(ze_driver_npu_dditable_ext_decorator&&) = delete;

    ze_driver_npu_dditable_ext_decorator& operator=(const ze_driver_npu_dditable_ext_decorator&) = delete;
    ze_driver_npu_dditable_ext_decorator& operator=(ze_driver_npu_dditable_ext_decorator&&) = delete;

    void throwWhenUnsupported(std::string_view func, uint32_t since) {
        if (_driverExtVersion < since) {
            OPENVINO_THROW("Driver extension function ",
                           func,
                           " is only available with version ",
                           ZE_MAJOR_VERSION(since),
                           ".",
                           ZE_MINOR_VERSION(since),
                           " or later");
        }
    }

public:
    ze_driver_npu_dditable_ext_decorator(ze_driver_npu_dditable_ext_t* impl, uint32_t driverExtVersion)
        : _impl(impl),
          _driverExtVersion(driverExtVersion) {}
    ~ze_driver_npu_dditable_ext_decorator() = default;

    inline uint32_t version() const {
        return _driverExtVersion;
    }

    // version 1.0
    ze_result_t ZE_APICALL pfnGetExtension(ze_driver_handle_t hDriver, ze_driver_extension_npu_ext_t* pExtension) {
        throwWhenUnsupported("pfnGetExtension", ZE_DRIVER_NPU_EXT_VERSION_1_0);
        return _impl->pfnGetExtension(hDriver, pExtension);
    }
};

/**
 * @brief Context function wrappers
 * @details Use function wrappers for function from within higher driver versions in order to throw when loaded driver
 * is older than required
 */
struct ze_context_npu_dditable_ext_decorator final {
private:
    ze_context_npu_dditable_ext_t* const _impl;
    const uint32_t _contextExtVersion;

    ze_context_npu_dditable_ext_decorator(const ze_context_npu_dditable_ext_decorator&) = delete;
    ze_context_npu_dditable_ext_decorator(ze_context_npu_dditable_ext_decorator&&) = delete;

    ze_context_npu_dditable_ext_decorator& operator=(const ze_context_npu_dditable_ext_decorator&) = delete;
    ze_context_npu_dditable_ext_decorator& operator=(ze_context_npu_dditable_ext_decorator&&) = delete;

    void throwWhenUnsupported(std::string_view func, uint32_t since) {
        if (_contextExtVersion < since) {
            OPENVINO_THROW("Driver Context extension function ",
                           func,
                           " is only available with version ",
                           ZE_MAJOR_VERSION(since),
                           ".",
                           ZE_MINOR_VERSION(since),
                           " or later");
        }
    }

public:
    ze_context_npu_dditable_ext_decorator(ze_context_npu_dditable_ext_t* impl, uint32_t contextExtVersion)
        : _impl(impl),
          _contextExtVersion(contextExtVersion) {}
    ~ze_context_npu_dditable_ext_decorator() = default;

    inline uint32_t version() const {
        return _contextExtVersion;
    }

    // version 1.0
    ze_result_t ZE_APICALL pfnSetProperties(ze_context_handle_t hContext,
                                            ze_context_properties_npu_ext_t* contextProperties) {
        throwWhenUnsupported("pfnSetProperties", ZE_CONTEXT_NPU_EXT_VERSION_1_0);
        return _impl->pfnSetProperties(hContext, contextProperties);
    }

    ze_result_t ZE_APICALL pfnReleaseMemory(ze_context_handle_t hContext) {
        throwWhenUnsupported("pfnReleaseMemory", ZE_CONTEXT_NPU_EXT_VERSION_1_0);
        return _impl->pfnReleaseMemory(hContext);
    }
};

using ze_graph_dditable_ext_curr_t = ze_graph_dditable_ext_decorator;
using ze_command_queue_npu_dditable_ext_curr_t = ze_command_queue_npu_dditable_ext_decorator;
using ze_graph_profiling_dditable_ext_curr_t = ze_graph_profiling_dditable_ext_decorator;
using ze_driver_npu_dditable_ext_curr_t = ze_driver_npu_dditable_ext_decorator;
using ze_context_npu_dditable_ext_curr_t = ze_context_npu_dditable_ext_decorator;

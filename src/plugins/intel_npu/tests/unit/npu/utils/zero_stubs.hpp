// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "intel_npu/utils/zero/icontext.hpp"
#include "intel_npu/utils/zero/idevice.hpp"
#include "intel_npu/utils/zero/idriver.hpp"
#include "intel_npu/utils/zero/iext_tables.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"
#include "openvino/core/except.hpp"

// Stubs of the interfaces of the driver, the device and the context. They give the answers the tests look at and no
// level zero is needed to build them, the handles are the addresses of their members.
namespace zero_stubs {

using ::intel_npu::IContext;
using ::intel_npu::IDevice;
using ::intel_npu::IDriver;
using ::intel_npu::IExtTables;

inline constexpr uint32_t kOrdinal = 3;

// Puts functions of the ZeroApi instance in place of the ones of the loader, and puts the original ones back when it is
// destroyed, also when a test stops half way. When the loader is not on the machine, available() is false and the
// test is to skip.
class ZeroApiOverride {
public:
    ZeroApiOverride() {
        try {
            _api = intel_npu::ZeroApi::get_instance();
        } catch (...) {
            _api = nullptr;
        }
    }
    ZeroApiOverride(const ZeroApiOverride&) = delete;
    ZeroApiOverride& operator=(const ZeroApiOverride&) = delete;
    ~ZeroApiOverride() {
        for (auto it = _restore.rbegin(); it != _restore.rend(); ++it) {
            (*it)();
        }
    }

    bool available() const {
        return _api != nullptr;
    }

    // How many users the loader has, for the tests that look at who keeps it loaded.
    long useCount() const {
        return _api.use_count();
    }

    // `member` and `stub` must have the same type, so a stub that does not match the function is a compile error.
    template <class Function>
    void replace(Function intel_npu::ZeroApi::* member, Function stub) {
        OPENVINO_ASSERT(_api != nullptr, "The level zero loader is not available, check available() first");
        auto original = (*_api).*member;
        (*_api).*member = stub;
        _restore.emplace_back([api = _api, member, original] {
            (*api).*member = original;
        });
    }

private:
    std::shared_ptr<intel_npu::ZeroApi> _api;
    std::vector<std::function<void()>> _restore;
};

// Only gives the answers the tests look at.
class StubExtTables final : public IExtTables {
public:
    std::shared_ptr<ze_graph_dditable_ext_curr_t> getGraphExt() const override {
        return graph;
    }
    std::shared_ptr<ze_command_queue_npu_dditable_ext_curr_t> getCommandQueueExt() const override {
        ++commandQueueExtReads;
        return commandQueue;
    }
    std::shared_ptr<ze_graph_profiling_dditable_ext_curr_t> getProfilingExt() const override {
        return profiling;
    }

    std::shared_ptr<ze_graph_dditable_ext_curr_t> graph;
    std::shared_ptr<ze_graph_profiling_dditable_ext_curr_t> profiling;
    std::shared_ptr<ze_command_queue_npu_dditable_ext_curr_t> commandQueue;
    mutable int commandQueueExtReads = 0;
};

class StubDriver final : public IDriver {
public:
    explicit StubDriver(bool qosSupported = false) : _qosSupported(qosSupported) {}

    void* getHandle() const override {
        return &_handle;
    }
    uint32_t getApiVersion() const override {
        return _apiVersion;
    }
    uint32_t getDriverVersion() const override {
        return 0;
    }
    uint32_t getMutableCommandListExtVersion() const override {
        return _mutableCommandListExtVersion;
    }
    bool isCommandQueueExtSupported() const override {
        return false;
    }
    bool isLUIDExtSupported() const override {
        return false;
    }
    bool isContextExtSupported() const override {
        return false;
    }
    bool isCommandQueueSetPrioritySupported() const override {
        return _setPrioritySupported;
    }
    bool isCommandQueueQosSupported() const override {
        return _qosSupported;
    }
    bool isCommandQueueDeviceSyncSupported() const override {
        return false;
    }
    bool isExternalMemoryMappingSupported() const override {
        return false;
    }
    std::shared_ptr<IExtTables> getExtTables() const override {
        return tables;
    }

    // The table of the command queue extension, with the version the driver negotiated and the function it has.
    void setCommandQueueTable(ze_pfnCommandQueueSetWorkloadType_ext_t setWorkloadType, uint32_t version) {
        _commandQueueImpl.pfnSetWorkloadType = setWorkloadType;
        tables->commandQueue = std::make_shared<ze_command_queue_npu_dditable_ext_curr_t>(&_commandQueueImpl, version);
    }

    void setApiVersion(uint32_t version) {
        _apiVersion = version;
    }
    void setMutableCommandListExtVersion(uint32_t version) {
        _mutableCommandListExtVersion = version;
    }
    void setPrioritySupported(bool supported) {
        _setPrioritySupported = supported;
    }
    // The table of the profiling extension, with the functions the driver has and the version it negotiated.
    void setProfilingTable(const ze_graph_profiling_dditable_ext_t& impl, uint32_t version) {
        _profilingImpl = impl;
        tables->profiling = std::make_shared<ze_graph_profiling_dditable_ext_curr_t>(&_profilingImpl, version);
    }
    // The table of the graph extension with the version the driver negotiated. Its functions are empty.
    void setGraphTable(uint32_t version) {
        tables->graph = std::make_shared<ze_graph_dditable_ext_curr_t>(&_graphImpl, version);
    }

    std::shared_ptr<StubExtTables> tables = std::make_shared<StubExtTables>();

private:
    bool _qosSupported;
    uint32_t _apiVersion = ZE_API_VERSION_1_11;
    uint32_t _mutableCommandListExtVersion = 0;
    bool _setPrioritySupported = false;
    mutable int _handle = 0;
    ze_command_queue_npu_dditable_ext_t _commandQueueImpl = {};
    ze_graph_dditable_ext_t _graphImpl = {};
    ze_graph_profiling_dditable_ext_t _profilingImpl = {};
};

class StubDevice final : public IDevice {
public:
    explicit StubDevice(std::shared_ptr<IDriver> driver) : _driver(std::move(driver)) {}

    void* getHandle() const override {
        return &_handle;
    }
    std::shared_ptr<IDriver> getDriver() const override {
        return _driver;
    }
    std::string getName() const override {
        return {};
    }
    std::string getFullDeviceName() const override {
        return {};
    }
    DeviceProperties getDeviceProperties() const override {
        return {};
    }
    bool validateCompatibilityDescriptor(const std::string&) const override {
        return false;
    }
    Uuid getUuid() const override {
        return {};
    }
    ov::device::LUID getLUID() const override {
        return {};
    }
    uint32_t getSubDevId() const override {
        return 0;
    }
    uint32_t getMaxNumSlices() const override {
        return 0;
    }
    ov::device::PCIInfo getPciInfo() const override {
        return {};
    }
    ov::device::Type getDeviceType() const override {
        return ov::device::Type::INTEGRATED;
    }
    std::map<ov::element::Type, float> getGops() const override {
        return {};
    }
    CompilerProperties getCompilerProperties() const override {
        return {};
    }
    uint32_t getCommandQueueGroupOrdinal() const override {
        return kOrdinal;
    }
    bool isExternalMemoryStandardAllocationSupported() const override {
        return false;
    }
    bool isExternalMemoryFdWin32Supported() const override {
        return false;
    }
    bool isLost() const override {
        return false;
    }

private:
    std::shared_ptr<IDriver> _driver;
    mutable int _handle = 0;
};

class StubContext final : public IContext {
public:
    explicit StubContext(std::shared_ptr<IDriver> driver) : _driver(std::move(driver)) {}

    void* getHandle() const override {
        return &_handle;
    }
    std::shared_ptr<IDriver> getDriver() const override {
        return _driver;
    }
    uint64_t getAllocMemSize() const override {
        return 0;
    }
    uint64_t getTotalMemSize() const override {
        return 0;
    }
    void setOptions(const uint32_t) override {}
    void clearOptions(const uint32_t) override {}

private:
    std::shared_ptr<IDriver> _driver;
    mutable int _handle = 0;
};

}  // namespace zero_stubs

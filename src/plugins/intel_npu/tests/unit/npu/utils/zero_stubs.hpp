// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "intel_npu/utils/zero/icontext.hpp"
#include "intel_npu/utils/zero/idevice.hpp"
#include "intel_npu/utils/zero/idriver.hpp"
#include "intel_npu/utils/zero/iext_tables.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_context.hpp"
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
    std::shared_ptr<intel_npu::ZeroMem> allocateMemory(const size_t,
                                                       const size_t,
                                                       const bool,
                                                       const intel_npu::AllocationInfo&) override {
        return nullptr;
    }
    std::shared_ptr<intel_npu::ZeroMem> importSharedMemory(const bool,
                                                           const void*,
                                                           const size_t,
                                                           const intel_npu::AllocationInfo&) override {
        return nullptr;
    }
    std::shared_ptr<intel_npu::ZeroMem> importStandardAllocation(const bool,
                                                                 const void*,
                                                                 const size_t,
                                                                 const bool,
                                                                 const intel_npu::AllocationInfo&) override {
        return nullptr;
    }

private:
    std::shared_ptr<IDriver> _driver;
    mutable int _handle = 0;
};

// Host memory aligned to the standard page size, what a user gives to be imported.
class PageBuffer {
public:
    explicit PageBuffer(size_t pages) : _data(::operator new(pages* kPageSize, std::align_val_t(kPageSize))) {}
    PageBuffer(const PageBuffer&) = delete;
    PageBuffer& operator=(const PageBuffer&) = delete;
    ~PageBuffer() {
        ::operator delete(_data, std::align_val_t(kPageSize));
    }

    uint8_t* page(size_t index) const {
        return static_cast<uint8_t*>(_data) + index * kPageSize;
    }

    static constexpr size_t kPageSize = 4096;

private:
    void* _data;
};

// The level zero functions of the contexts and of the host memory, with a registry of what is allocated or imported in
// every context. It is what lets the real ZeroContext, ZeroMem and memory pool run without a driver.
class FakeZeroMemory {
public:
    static FakeZeroMemory& instance() {
        static FakeZeroMemory fake;
        return fake;
    }

    // Puts the functions in the ZeroApi instance and forgets everything a previous test did.
    void install(ZeroApiOverride& api) {
        reset();
        api.replace(&intel_npu::ZeroApi::zeContextCreate, &contextCreate);
        api.replace(&intel_npu::ZeroApi::zeContextDestroy, &contextDestroy);
        api.replace(&intel_npu::ZeroApi::zeMemAllocHost, &memAllocHost);
        api.replace(&intel_npu::ZeroApi::zeMemFree, &memFree);
        api.replace(&intel_npu::ZeroApi::zeMemGetAllocProperties, &memGetAllocProperties);
    }

    std::shared_ptr<intel_npu::ZeroContext> makeContext() {
        static ze_context_npu_dditable_ext_t contextImpl = {};
        return std::make_shared<intel_npu::ZeroContext>(
            std::make_shared<StubDriver>(),
            std::make_shared<ze_context_npu_dditable_ext_curr_t>(&contextImpl, 0));
    }

    size_t liveAllocations() {
        std::lock_guard<std::mutex> lock(_mutex);
        return _allocations.size();
    }

    std::atomic<int> allocCalls{0};
    std::atomic<int> freeCalls{0};
    std::atomic<int> contextDestroyCalls{0};
    // what zeMemAllocHost and zeMemFree answer
    std::atomic<ze_result_t> allocResult{ZE_RESULT_SUCCESS};
    std::atomic<ze_result_t> freeResult{ZE_RESULT_SUCCESS};
    // the flags of the last allocation or import
    std::atomic<uint32_t> lastAllocFlags{0};
    // called by zeMemFree before the memory is released, set it before starting any thread
    std::function<void()> onFree;
    // called by zeMemGetAllocProperties before the memory is looked up, set it before starting any thread
    std::function<void()> onGetAllocProperties;

private:
    struct Allocation {
        size_t size;
        uint64_t id;
        ze_memory_type_t type;
        bool owned;
    };
    using Key = std::pair<ze_context_handle_t, const uint8_t*>;

    FakeZeroMemory() = default;
    ~FakeZeroMemory() {
        reset();
    }

    static void release(const Key& key) {
        ::operator delete(const_cast<uint8_t*>(key.second), std::align_val_t(PageBuffer::kPageSize));
    }

    void reset() {
        std::lock_guard<std::mutex> lock(_mutex);
        // what a destroyed context left behind
        for (const auto& [key, allocation] : _allocations) {
            if (allocation.owned) {
                release(key);
            }
        }
        _allocations.clear();
        allocCalls = 0;
        freeCalls = 0;
        contextDestroyCalls = 0;
        allocResult = ZE_RESULT_SUCCESS;
        freeResult = ZE_RESULT_SUCCESS;
        lastAllocFlags = 0;
        onFree = nullptr;
        onGetAllocProperties = nullptr;
    }

    static ze_result_t ZE_APICALL contextCreate(ze_driver_handle_t,
                                                const ze_context_desc_t*,
                                                ze_context_handle_t* context) {
        *context = reinterpret_cast<ze_context_handle_t>(++instance()._lastContext);
        return ZE_RESULT_SUCCESS;
    }

    static ze_result_t ZE_APICALL contextDestroy(ze_context_handle_t) {
        ++instance().contextDestroyCalls;
        return ZE_RESULT_SUCCESS;
    }

    static ze_result_t ZE_APICALL
    memAllocHost(ze_context_handle_t context, const ze_host_mem_alloc_desc_t* desc, size_t size, size_t, void** ptr) {
        auto& fake = instance();
        ++fake.allocCalls;
        fake.lastAllocFlags = desc->flags;
        if (fake.allocResult != ZE_RESULT_SUCCESS) {
            return fake.allocResult;
        }

        Allocation allocation{size, 0, ZE_MEMORY_TYPE_HOST, true};
        const auto* extension = static_cast<const ze_base_desc_t*>(desc->pNext);
        if (extension != nullptr && extension->stype == ZE_STRUCTURE_TYPE_EXTERNAL_MEMMAP_SYSMEM_EXT_DESC) {
            *ptr = static_cast<const ze_external_memmap_sysmem_ext_desc_t*>(desc->pNext)->pSystemMemory;
            allocation.type = ZE_MEMORY_TYPE_HOST_IMPORTED;
            allocation.owned = false;
        } else {
            *ptr = ::operator new(size, std::align_val_t(PageBuffer::kPageSize));
        }

        std::lock_guard<std::mutex> lock(fake._mutex);
        allocation.id = ++fake._lastId;
        fake._allocations[{context, static_cast<const uint8_t*>(*ptr)}] = allocation;
        return ZE_RESULT_SUCCESS;
    }

    static ze_result_t ZE_APICALL memFree(ze_context_handle_t context, void* ptr) {
        auto& fake = instance();
        ++fake.freeCalls;
        if (fake.onFree) {
            fake.onFree();
        }

        std::lock_guard<std::mutex> lock(fake._mutex);
        const auto it = fake._allocations.find({context, static_cast<const uint8_t*>(ptr)});
        if (it == fake._allocations.end()) {
            return ZE_RESULT_ERROR_INVALID_ARGUMENT;
        }
        if (it->second.owned) {
            release(it->first);
        }
        fake._allocations.erase(it);
        return fake.freeResult;
    }

    static ze_result_t ZE_APICALL memGetAllocProperties(ze_context_handle_t context,
                                                        const void* ptr,
                                                        ze_memory_allocation_properties_t* properties,
                                                        ze_device_handle_t*) {
        auto& fake = instance();
        if (fake.onGetAllocProperties) {
            fake.onGetAllocProperties();
        }
        const auto* address = static_cast<const uint8_t*>(ptr);
        properties->type = ZE_MEMORY_TYPE_UNKNOWN;
        properties->id = 0;

        std::lock_guard<std::mutex> lock(fake._mutex);
        auto it = fake._allocations.upper_bound({context, address});
        if (it != fake._allocations.begin()) {
            --it;
            if (it->first.first == context && address < it->first.second + it->second.size) {
                properties->type = it->second.type;
                properties->id = it->second.id;
            }
        }
        return ZE_RESULT_SUCCESS;
    }

    std::mutex _mutex;
    std::map<Key, Allocation> _allocations;
    uint64_t _lastId = 0;
    std::atomic<uintptr_t> _lastContext{0};
};

}  // namespace zero_stubs

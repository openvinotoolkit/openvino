// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_wrappers.hpp"

#include <functional>

#include "intel_npu/utils/zero/idriver.hpp"
#include "intel_npu/utils/zero/iext_tables.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"

namespace intel_npu {

CommandQueueDesc::CommandQueueDesc() {
    updateKey();
}
CommandQueueDesc::CommandQueueDesc(ze_command_queue_priority_t priority,
                                   std::optional<ze_command_queue_workload_type_t> workload,
                                   std::optional<ze_command_queue_qos_ext_t> qos,
                                   uint32_t options,
                                   const void* owner_tag,
                                   bool shared_common_queue)
    : _priority(priority),
      _workload(workload),
      _qos(qos),
      _options(options),
      _owner_tag(owner_tag),
      _shared_common_queue(shared_common_queue) {
    updateKey();
}
void CommandQueueDesc::setPriority(ze_command_queue_priority_t priority) {
    _priority = priority;
    updateKey();
}
void CommandQueueDesc::setWorkload(std::optional<ze_command_queue_workload_type_t> workload) {
    _workload = workload;
    updateKey();
}
void CommandQueueDesc::setQos(std::optional<ze_command_queue_qos_ext_t> qos) {
    _qos = qos;
    updateKey();
}
bool CommandQueueDesc::operator==(const CommandQueueDesc& other) const {
    if (_priority != other._priority || _workload != other._workload || _qos != other._qos ||
        _options != other._options || _shared_common_queue != other._shared_common_queue) {
        return false;
    }

    const bool use_owner_tag = ownerTagRequired();
    const bool other_use_owner_tag = other.ownerTagRequired();
    if (use_owner_tag || other_use_owner_tag) {
        if (_owner_tag == nullptr || other._owner_tag == nullptr || _owner_tag != other._owner_tag) {
            return false;
        }
    }

    return true;
}
bool CommandQueueDesc::ownerTagRequired() const {
    return !_shared_common_queue;
}
void CommandQueueDesc::updateKey() {
    uint64_t hash = zero_hashing::kFnvOffsetBasis64;
    hash = zero_hashing::hashCombine64(hash, static_cast<uint64_t>(_priority));
    if (_workload.has_value()) {
        hash = zero_hashing::hashCombine64(hash, 1ULL);
        hash = zero_hashing::hashCombine64(hash, static_cast<uint64_t>(_workload.value()));
    } else {
        hash = zero_hashing::hashCombine64(hash, 0ULL);
    }
    if (_qos.has_value()) {
        hash = zero_hashing::hashCombine64(hash, 1ULL);
        hash = zero_hashing::hashCombine64(hash, static_cast<uint64_t>(_qos.value()));
    } else {
        hash = zero_hashing::hashCombine64(hash, 0ULL);
    }
    hash = zero_hashing::hashCombine64(hash, static_cast<uint64_t>(_options));
    hash = zero_hashing::hashCombine64(hash, static_cast<uint64_t>(_shared_common_queue));

    const bool use_owner_tag = ownerTagRequired();
    if (use_owner_tag) {
        OPENVINO_ASSERT(_owner_tag != nullptr, "owner_tag must not be null when shared_common_queue is disabled");
        hash = zero_hashing::hashCombine64(hash, std::hash<const void*>{}(_owner_tag));
    }

    _key = hash;
}

EventPool::EventPool(const std::shared_ptr<IContext>& context,
                     const std::shared_ptr<IDevice>& device,
                     uint32_t event_count)
    : _context(context),
      _device(device),
      _log("EventPool", Logger::global().level()) {
    ze_event_pool_desc_t event_pool_desc = {ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
                                            nullptr,
                                            ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
                                            event_count};
    auto device_handle = static_cast<ze_device_handle_t>(_device->getHandle());
    THROW_ON_FAIL_FOR_LEVELZERO("zeEventPoolCreate",
                                zeEventPoolCreate(static_cast<ze_context_handle_t>(_context->getHandle()),
                                                  &event_pool_desc,
                                                  1,
                                                  &device_handle,
                                                  &_handle));
}
EventPool::~EventPool() {
    if (_context->getHandle() == nullptr || _handle == nullptr) {
        _log.warning("Context or EventPool handle is null during destruction. EventPool might be already destroyed.");
        _handle = nullptr;
        return;
    }

    auto result = zeEventPoolDestroy(_handle);
    if (ZE_RESULT_SUCCESS == result) {
        _handle = nullptr;
    } else {
        _log.error("zeEventPoolDestroy failed %#X", uint64_t(result));
    }
}

Event::Event(const std::shared_ptr<EventPool>& event_pool, uint32_t event_index)
    : _event_pool(event_pool),
      _log("Event", Logger::global().level()) {
    ze_event_desc_t event_desc = {ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, event_index, 0, 0};
    THROW_ON_FAIL_FOR_LEVELZERO("zeEventCreate", zeEventCreate(_event_pool->handle(), &event_desc, &_handle));
}
void Event::AppendSignalEvent(CommandList& command_list) const {
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandListAppendSignalEvent",
                                zeCommandListAppendSignalEvent(command_list.handle(), _handle));
}
void Event::AppendWaitOnEvent(CommandList& command_list) {
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandListAppendWaitOnEvents",
                                zeCommandListAppendWaitOnEvents(command_list.handle(), 1, &_handle));
}
void Event::AppendEventReset(CommandList& command_list) const {
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandListAppendEventReset",
                                zeCommandListAppendEventReset(command_list.handle(), _handle));
}
void Event::hostSynchronize() const {
    THROW_ON_FAIL_FOR_LEVELZERO("zeEventHostSynchronize", zeEventHostSynchronize(_handle, UINT64_MAX));
}
void Event::reset() const {
    THROW_ON_FAIL_FOR_LEVELZERO("zeEventHostReset", zeEventHostReset(_handle));
}
Event::~Event() {
    if (_event_pool->getZeroContext() == nullptr || _handle == nullptr) {
        _log.warning("Context or Event handle is null during destruction. Event might be already destroyed.");
        return;
    }

    auto result = zeEventDestroy(_handle);
    if (ZE_RESULT_SUCCESS == result) {
        _handle = nullptr;
    } else {
        _log.error("zeEventDestroy failed %#X", uint64_t(result));
    }
}

CommandList::CommandList(const std::shared_ptr<IContext>& context, const std::shared_ptr<IDevice>& device)
    : _context(context),
      _device(device),
      _log("CommandList", Logger::global().level()) {
    const auto driver = _device->getDriver();
    _graph_ext = driver->getExtTables()->getGraphExt();
    _drv_api_version = static_cast<ze_api_version_t>(driver->getApiVersion());

    ze_mutable_command_list_exp_desc_t mutable_desc = {ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_DESC, nullptr, 0};
    ze_command_list_desc_t desc = {ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
                                   &mutable_desc,
                                   _device->getCommandQueueGroupOrdinal(),
                                   0};
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandListCreate",
                                zeCommandListCreate(static_cast<ze_context_handle_t>(_context->getHandle()),
                                                    static_cast<ze_device_handle_t>(_device->getHandle()),
                                                    &desc,
                                                    &_handle));

    try {
        uint32_t mutable_command_list_ext_version = driver->getMutableCommandListExtVersion();
        if (mutable_command_list_ext_version >= ZE_MAKE_VERSION(1, 0)) {
            ze_mutable_command_id_exp_desc_t mutable_cmd_id_desc = {};

            mutable_cmd_id_desc.stype = ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_ID_EXP_DESC;

            if (mutable_command_list_ext_version >= ZE_MAKE_VERSION(1, 1)) {
                mutable_cmd_id_desc.flags = ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENTS;
            } else {
                mutable_cmd_id_desc.flags = ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENT_DEPRECATED;
            };

            auto result = zeCommandListGetNextCommandIdExp(_handle, &mutable_cmd_id_desc, &_command_id);
            if (result == ZE_RESULT_ERROR_INVALID_ENUMERATION) {
                // If ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENTS is not supported by the driver, try again with
                // ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENT_DEPRECATED
                mutable_cmd_id_desc.flags = ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENT_DEPRECATED;

                THROW_ON_FAIL_FOR_LEVELZERO(
                    "zeCommandListGetNextCommandIdExp",
                    zeCommandListGetNextCommandIdExp(_handle, &mutable_cmd_id_desc, &_command_id));
            } else {
                THROW_ON_FAIL_FOR_LEVELZERO("zeCommandListGetNextCommandIdExp", result);
            }
        }
    } catch (...) {
        auto result = zeCommandListDestroy(_handle);
        _handle = nullptr;
        if (ZE_RESULT_SUCCESS != result) {
            _log.error("zeCommandListDestroy failed %#X", uint64_t(result));
        }

        throw;
    }
}
void CommandList::reset() const {
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandListReset", zeCommandListReset(_handle));
}
void CommandList::appendMemoryCopy(void* dst, const void* src, const std::size_t size) const {
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandListAppendMemoryCopy",
                                zeCommandListAppendMemoryCopy(_handle, dst, src, size, nullptr, 0, nullptr));
}
void CommandList::appendGraphInitialize(const ze_graph_handle_t& graph_handle) const {
    ze_result_t result = _graph_ext->pfnAppendGraphInitialize(_handle, graph_handle, nullptr, 0, nullptr);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnAppendGraphInitialize", result, (*_graph_ext));
}
void CommandList::appendGraphExecute(void* graph_handle, void* profiling_query_handle) const {
    ze_result_t result =
        _graph_ext->pfnAppendGraphExecute(_handle,
                                          static_cast<ze_graph_handle_t>(graph_handle),
                                          static_cast<ze_graph_profiling_query_handle_t>(profiling_query_handle),
                                          nullptr,
                                          0,
                                          nullptr);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnAppendGraphExecute", result, (*_graph_ext));
}
void CommandList::appendNpuTimestamp(uint64_t* timestamp_buff) const {
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandListAppendWriteGlobalTimestamp",
                                zeCommandListAppendWriteGlobalTimestamp(_handle, timestamp_buff, nullptr, 0, nullptr));
}
void CommandList::appendBarrier() const {
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandListAppendBarrier", zeCommandListAppendBarrier(_handle, nullptr, 0, nullptr));
}
void CommandList::close() const {
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandListClose", zeCommandListClose(_handle));
}
CommandList::~CommandList() {
    if (_context->getHandle() == nullptr || _handle == nullptr) {
        _log.warning(
            "Context or CommandList handle is null during destruction. CommandList might be already destroyed.");
        _handle = nullptr;
        return;
    }

    auto result = zeCommandListDestroy(_handle);
    if (ZE_RESULT_SUCCESS == result) {
        _handle = nullptr;
    } else {
        _log.error("zeCommandListDestroy failed %#X", uint64_t(result));
    }
}
void CommandList::updateMutableCommandList(uint32_t index, const void* data) const {
    ze_mutable_graph_argument_exp_desc_t desc = {};

    desc.stype = (_drv_api_version >= ZE_MAKE_VERSION(1, 11))
                     ? ZE_STRUCTURE_TYPE_MUTABLE_GRAPH_ARGUMENT_EXP_DESC
                     : static_cast<ze_structure_type_t>(ZE_STRUCTURE_TYPE_MUTABLE_GRAPH_ARGUMENT_EXP_DESC_DEPRECATED);
    desc.commandId = _command_id;
    desc.argIndex = index;
    desc.pArgValue = data;

    ze_mutable_commands_exp_desc_t mutable_commands_exp_desc_t = {ZE_STRUCTURE_TYPE_MUTABLE_COMMANDS_EXP_DESC,
                                                                  &desc,
                                                                  0};

    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandListUpdateMutableCommandsExp",
                                zeCommandListUpdateMutableCommandsExp(_handle, &mutable_commands_exp_desc_t));
}
void CommandList::updateMutableCommandListWithStrides(uint32_t index,
                                                      const void* data,
                                                      const std::vector<size_t>& strides) const {
    ze_mutable_graph_argument_exp_desc_t desc = {};

    desc.stype = (_drv_api_version >= ZE_MAKE_VERSION(1, 11))
                     ? ZE_STRUCTURE_TYPE_MUTABLE_GRAPH_ARGUMENT_EXP_DESC
                     : static_cast<ze_structure_type_t>(ZE_STRUCTURE_TYPE_MUTABLE_GRAPH_ARGUMENT_EXP_DESC_DEPRECATED);
    desc.commandId = _command_id;
    desc.argIndex = index;
    desc.pArgValue = data;

    ze_graph_argument_value_strides_t strides_value = {};
    if (!strides.empty()) {
        if (_graph_ext->version() < ZE_MAKE_VERSION(1, 15)) {
            OPENVINO_THROW("Strides are not supported by the current driver version.");
        }

        if (strides.size() > ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE) {
            OPENVINO_THROW("The driver does not support strides with more than",
                           ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE,
                           "dimensions.");
        }

        strides_value.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_STRIDES;
        for (size_t i = 0; i < strides.size(); ++i) {
            if (strides[i] > std::numeric_limits<uint32_t>::max()) {
                OPENVINO_THROW("Stride value exceeds uint32_t range supported by the driver");
            }
            strides_value.userStrides[i] = static_cast<uint32_t>(strides[i]);
        }

        desc.pNext = &strides_value;
    }

    ze_mutable_commands_exp_desc_t mutable_commands_exp_desc_t = {ZE_STRUCTURE_TYPE_MUTABLE_COMMANDS_EXP_DESC,
                                                                  &desc,
                                                                  0};

    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandListUpdateMutableCommandsExp",
                                zeCommandListUpdateMutableCommandsExp(_handle, &mutable_commands_exp_desc_t));
}

CommandQueue::CommandQueue(const std::shared_ptr<IContext>& context,
                           const std::shared_ptr<IDevice>& device,
                           const CommandQueueDesc& desc)
    : _context(context),
      _device(device),
      _desc(desc),
      _log("CommandQueue", Logger::global().level()) {
    const auto driver = _device->getDriver();
    _command_queue_ext = driver->getExtTables()->getCommandQueueExt();
    _qos_supported = driver->isCommandQueueQosSupported();
    _set_priority_supported = driver->isCommandQueueSetPrioritySupported();

    ze_command_queue_desc_t ze_queue_desc = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
                                             nullptr,
                                             _device->getCommandQueueGroupOrdinal(),
                                             0,
                                             0,
                                             ZE_COMMAND_QUEUE_MODE_DEFAULT,
                                             _desc.priority()};
    ze_command_queue_desc_npu_ext_t turbo_cfg = {};
    ze_command_queue_desc_npu_ext_2_t command_queue_desc = {};

    if (_desc.options()) {
        if (_command_queue_ext->version() == ZE_MAKE_VERSION(1, 0)) {
            turbo_cfg.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT;
            turbo_cfg.turbo = _desc.options() & ZE_NPU_COMMAND_QUEUE_OPTION_TURBO;
            ze_queue_desc.pNext = &turbo_cfg;
        } else if (_command_queue_ext->version() > ZE_MAKE_VERSION(1, 0)) {
            command_queue_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT_2;
            command_queue_desc.options = _desc.options();
            ze_queue_desc.pNext = &command_queue_desc;
        }
    }

    ze_command_queue_qos_ext_desc_t qos_desc = {};
    if (_desc.qos().has_value()) {
        if (!_qos_supported) {
            OPENVINO_THROW("The QoS property is not supported by the current Driver Version!");
        }
        qos_desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_QOS_EXT_DESC;
        qos_desc.pNext = ze_queue_desc.pNext;
        qos_desc.qos = _desc.qos().value();
        ze_queue_desc.pNext = &qos_desc;
    }

    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandQueueCreate",
                                zeCommandQueueCreate(static_cast<ze_context_handle_t>(_context->getHandle()),
                                                     static_cast<ze_device_handle_t>(_device->getHandle()),
                                                     &ze_queue_desc,
                                                     &_handle));

    if (_desc.workload().has_value()) {
        try {
            setWorkloadType(_desc.workload().value());
        } catch (...) {
            auto result = zeCommandQueueDestroy(_handle);
            _handle = nullptr;
            if (ZE_RESULT_SUCCESS != result) {
                _log.error("zeCommandQueueDestroy failed %#X", uint64_t(result));
            }

            throw;
        }
    }
}
void CommandQueue::setWorkloadType(ze_command_queue_workload_type_t workloadType) const {
    if (_command_queue_ext->version() < ZE_MAKE_VERSION(1, 0)) {
        OPENVINO_THROW("The WorkloadType property is not supported by the current Driver Version!");
    }
    THROW_ON_FAIL_FOR_LEVELZERO("zeSetWorkloadType", _command_queue_ext->pfnSetWorkloadType(_handle, workloadType));
}
void CommandQueue::setPriority(ze_command_queue_priority_t priority) const {
    if (!_set_priority_supported) {
        OPENVINO_THROW("The Priority property is not supported by the current Driver Version!");
    }
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandQueueSetPriorityExt", zeCommandQueueSetPriorityExt(_handle, priority));
}
void CommandQueue::setQos(ze_command_queue_qos_ext_t qos) const {
    if (!_qos_supported) {
        OPENVINO_THROW("The QoS property is not supported by the current Driver Version!");
    }
    ze_command_queue_qos_ext_desc_t qos_desc = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_QOS_EXT_DESC, nullptr, qos};
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandQueueSetQosExt", zeCommandQueueSetQosExt(_handle, &qos_desc));
}
ze_command_queue_qos_ext_properties_t CommandQueue::getQos() const {
    if (!_qos_supported) {
        OPENVINO_THROW("The QoS property is not supported by the current Driver Version!");
    }
    ze_command_queue_qos_ext_properties_t qos_properties = {};
    qos_properties.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_QOS_EXT_PROPERTIES;
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandQueueGetQosExt", zeCommandQueueGetQosExt(_handle, &qos_properties));
    return qos_properties;
}
void CommandQueue::executeCommandList(CommandList& command_list) const {
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandQueueExecuteCommandLists",
                                zeCommandQueueExecuteCommandLists(_handle, 1, &command_list._handle, nullptr));
}
void CommandQueue::executeCommandList(CommandList& command_list, Fence& fence) const {
    THROW_ON_FAIL_FOR_LEVELZERO("zeCommandQueueExecuteCommandLists",
                                zeCommandQueueExecuteCommandLists(_handle, 1, &command_list._handle, fence.handle()));
}
CommandQueue::~CommandQueue() {
    if (_context->getHandle() == nullptr || _handle == nullptr) {
        _log.warning(
            "Context or CommandQueue handle is null during destruction. CommandQueue might be already destroyed.");
        _handle = nullptr;
        return;
    }

    auto result = zeCommandQueueDestroy(_handle);
    if (ZE_RESULT_SUCCESS == result) {
        _handle = nullptr;
    } else {
        _log.error("zeCommandQueueDestroy failed %#X", uint64_t(result));
    }
}

Fence::Fence(const std::shared_ptr<CommandQueue>& command_queue)
    : _command_queue(command_queue),
      _log("Fence", Logger::global().level()) {
    ze_fence_desc_t fence_desc = {ZE_STRUCTURE_TYPE_FENCE_DESC, nullptr, 0};
    THROW_ON_FAIL_FOR_LEVELZERO("zeFenceCreate", zeFenceCreate(_command_queue->handle(), &fence_desc, &_handle));
}
void Fence::reset() const {
    THROW_ON_FAIL_FOR_LEVELZERO("zeFenceReset", zeFenceReset(_handle));
}
void Fence::hostSynchronize() const {
    THROW_ON_FAIL_FOR_LEVELZERO("zeFenceHostSynchronize", zeFenceHostSynchronize(_handle, UINT64_MAX));
}
Fence::~Fence() {
    if (_command_queue->getZeroContext() == nullptr || _handle == nullptr) {
        _log.warning("Context or Fence handle is null during destruction. Fence might be already destroyed.");
        _handle = nullptr;
        return;
    }

    auto result = zeFenceDestroy(_handle);
    if (ZE_RESULT_SUCCESS == result) {
        _handle = nullptr;
    } else {
        _log.error("zeFenceDestroy failed %#X", uint64_t(result));
    }
}

}  // namespace intel_npu

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_wrappers.hpp"

#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "npu/utils/zero_stubs.hpp"
#include "openvino/core/except.hpp"

// The command wrappers talk to level zero through the ZeroApi instance. Like the driver tests, these tests put their
// own functions in the instance (and put the original ones back), record what the wrappers pass to them and hand out
// made up handles, so no driver is needed. When the loader is not on the machine, these tests skip.

namespace {

using ::intel_npu::CommandList;
using ::intel_npu::CommandQueue;
using ::intel_npu::CommandQueueDesc;
using ::intel_npu::EventPool;
using ::zero_stubs::kOrdinal;
using ::zero_stubs::StubContext;
using ::zero_stubs::StubDevice;
using ::zero_stubs::StubDriver;
using ::zero_stubs::ZeroApiOverride;

CommandQueueDesc makeDesc(std::optional<ze_command_queue_workload_type_t> workload = std::nullopt,
                          std::optional<ze_command_queue_qos_ext_t> qos = std::nullopt,
                          uint32_t options = 0) {
    return CommandQueueDesc{ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH, workload, qos, options, nullptr, true};
}

// What the stubs of level zero were called with. The structures chained to a descriptor live on the stack of the
// caller, so they are copied while the stub runs.
struct ApiState {
    int queueCreateCalls = 0;
    ze_context_handle_t queueContext = nullptr;
    ze_device_handle_t queueDevice = nullptr;
    ze_command_queue_desc_t queueDesc = {};
    std::vector<ze_structure_type_t> queueChain;
    std::optional<ze_command_queue_desc_npu_ext_t> turboDesc;
    std::optional<ze_command_queue_desc_npu_ext_2_t> optionsDesc;
    std::optional<ze_command_queue_qos_ext_desc_t> qosDesc;
    int queueDestroyCalls = 0;
    ze_command_queue_handle_t destroyedQueue = nullptr;

    int listCreateCalls = 0;
    ze_context_handle_t listContext = nullptr;
    ze_device_handle_t listDevice = nullptr;
    uint32_t listOrdinal = 0;
    int listDestroyCalls = 0;
    ze_command_list_handle_t destroyedList = nullptr;

    int poolCreateCalls = 0;
    ze_context_handle_t poolContext = nullptr;
    uint32_t poolCount = 0;
    uint32_t poolDeviceCount = 0;
    ze_device_handle_t poolDevice = nullptr;
    int poolDestroyCalls = 0;
    ze_event_pool_handle_t destroyedPool = nullptr;

    int workloadCalls = 0;
    ze_command_queue_handle_t workloadQueue = nullptr;
    ze_command_queue_workload_type_t workloadType = ZE_WORKLOAD_TYPE_DEFAULT;

    int priorityCalls = 0;
    ze_command_queue_handle_t priorityQueue = nullptr;
    ze_command_queue_priority_t priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;

    int qosSetCalls = 0;
    ze_command_queue_handle_t qosSetQueue = nullptr;
    ze_command_queue_qos_ext_t qosSetLevel = ZE_COMMAND_QUEUE_QOS_EXT_DEFAULT;
    int qosGetCalls = 0;
    ze_command_queue_handle_t qosGetQueue = nullptr;

    // what the stub of the command id of the mutable command list answers, and what it was asked
    ze_result_t commandIdResult = ZE_RESULT_SUCCESS;
    bool commandIdRejectsGraphArguments = false;
    std::vector<uint32_t> commandIdFlags;
    ze_command_list_handle_t commandIdList = nullptr;

    int updateCalls = 0;
    ze_command_list_handle_t updateList = nullptr;
    ze_structure_type_t updateStype = ZE_STRUCTURE_TYPE_FORCE_UINT32;
    uint64_t updateCommandId = 0;
    uint32_t updateArgIndex = 0;
    const void* updateArgValue = nullptr;
    std::optional<ze_graph_argument_value_strides_t> updateStrides;
};

ApiState gApi;

const auto kQueueHandle = reinterpret_cast<ze_command_queue_handle_t>(0xA1);
const auto kListHandle = reinterpret_cast<ze_command_list_handle_t>(0xA2);
const auto kPoolHandle = reinterpret_cast<ze_event_pool_handle_t>(0xA3);

ze_result_t ZE_APICALL stub_zeCommandQueueCreate(ze_context_handle_t context,
                                                 ze_device_handle_t device,
                                                 const ze_command_queue_desc_t* desc,
                                                 ze_command_queue_handle_t* queue) {
    ++gApi.queueCreateCalls;
    gApi.queueContext = context;
    gApi.queueDevice = device;
    gApi.queueDesc = *desc;
    gApi.queueChain.clear();
    gApi.turboDesc.reset();
    gApi.optionsDesc.reset();
    gApi.qosDesc.reset();
    for (auto next = static_cast<const ze_base_desc_t*>(desc->pNext); next != nullptr;
         next = static_cast<const ze_base_desc_t*>(next->pNext)) {
        const auto stype = static_cast<ze_structure_type_t>(next->stype);
        gApi.queueChain.push_back(stype);
        if (stype == static_cast<ze_structure_type_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT)) {
            gApi.turboDesc = *reinterpret_cast<const ze_command_queue_desc_npu_ext_t*>(next);
        } else if (stype == static_cast<ze_structure_type_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT_2)) {
            gApi.optionsDesc = *reinterpret_cast<const ze_command_queue_desc_npu_ext_2_t*>(next);
        } else if (stype == static_cast<ze_structure_type_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_QOS_EXT_DESC)) {
            gApi.qosDesc = *reinterpret_cast<const ze_command_queue_qos_ext_desc_t*>(next);
        }
    }
    *queue = kQueueHandle;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stub_zeCommandQueueDestroy(ze_command_queue_handle_t queue) {
    ++gApi.queueDestroyCalls;
    gApi.destroyedQueue = queue;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stub_zeCommandListCreate(ze_context_handle_t context,
                                                ze_device_handle_t device,
                                                const ze_command_list_desc_t* desc,
                                                ze_command_list_handle_t* list) {
    ++gApi.listCreateCalls;
    gApi.listContext = context;
    gApi.listDevice = device;
    gApi.listOrdinal = desc->commandQueueGroupOrdinal;
    *list = kListHandle;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stub_zeCommandListDestroy(ze_command_list_handle_t list) {
    ++gApi.listDestroyCalls;
    gApi.destroyedList = list;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stub_zeEventPoolCreate(ze_context_handle_t context,
                                              const ze_event_pool_desc_t* desc,
                                              uint32_t deviceCount,
                                              ze_device_handle_t* devices,
                                              ze_event_pool_handle_t* pool) {
    ++gApi.poolCreateCalls;
    gApi.poolContext = context;
    gApi.poolCount = desc->count;
    gApi.poolDeviceCount = deviceCount;
    gApi.poolDevice = devices != nullptr ? devices[0] : nullptr;
    *pool = kPoolHandle;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stub_zeEventPoolDestroy(ze_event_pool_handle_t pool) {
    ++gApi.poolDestroyCalls;
    gApi.destroyedPool = pool;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stubSetWorkloadType(ze_command_queue_handle_t queue, ze_command_queue_workload_type_t type) {
    ++gApi.workloadCalls;
    gApi.workloadQueue = queue;
    gApi.workloadType = type;
    return ZE_RESULT_SUCCESS;
}

constexpr uint64_t kCommandId = 0x77;
constexpr ze_command_queue_qos_ext_t kReportedQos = ZE_COMMAND_QUEUE_QOS_EXT_HIGH;

ze_result_t ZE_APICALL stub_zeCommandQueueSetPriorityExt(ze_command_queue_handle_t queue,
                                                         ze_command_queue_priority_t priority) {
    ++gApi.priorityCalls;
    gApi.priorityQueue = queue;
    gApi.priority = priority;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stub_zeCommandQueueSetQosExt(ze_command_queue_handle_t queue,
                                                    const ze_command_queue_qos_ext_desc_t* desc) {
    ++gApi.qosSetCalls;
    gApi.qosSetQueue = queue;
    gApi.qosSetLevel = desc->qos;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stub_zeCommandQueueGetQosExt(ze_command_queue_handle_t queue,
                                                    ze_command_queue_qos_ext_properties_t* properties) {
    ++gApi.qosGetCalls;
    gApi.qosGetQueue = queue;
    properties->qos = kReportedQos;
    properties->isOverridden = true;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stub_zeCommandListGetNextCommandIdExp(ze_command_list_handle_t list,
                                                             const ze_mutable_command_id_exp_desc_t* desc,
                                                             uint64_t* commandId) {
    gApi.commandIdList = list;
    gApi.commandIdFlags.push_back(static_cast<uint32_t>(desc->flags));
    if (gApi.commandIdRejectsGraphArguments && (desc->flags & ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENTS) != 0) {
        return ZE_RESULT_ERROR_INVALID_ENUMERATION;
    }
    if (gApi.commandIdResult != ZE_RESULT_SUCCESS) {
        return gApi.commandIdResult;
    }
    *commandId = kCommandId;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stub_zeCommandListUpdateMutableCommandsExp(ze_command_list_handle_t list,
                                                                  const ze_mutable_commands_exp_desc_t* desc) {
    ++gApi.updateCalls;
    gApi.updateList = list;
    gApi.updateStrides.reset();
    const auto argument = static_cast<const ze_mutable_graph_argument_exp_desc_t*>(desc->pNext);
    gApi.updateStype = argument->stype;
    gApi.updateCommandId = argument->commandId;
    gApi.updateArgIndex = argument->argIndex;
    gApi.updateArgValue = argument->pArgValue;
    if (argument->pNext != nullptr) {
        gApi.updateStrides = *static_cast<const ze_graph_argument_value_strides_t*>(argument->pNext);
    }
    return ZE_RESULT_SUCCESS;
}

class ZeroWrappersTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!_api.available()) {
            GTEST_SKIP() << "The level zero loader is not available";
        }

        _api.replace(&intel_npu::ZeroApi::zeCommandQueueCreate, &stub_zeCommandQueueCreate);
        _api.replace(&intel_npu::ZeroApi::zeCommandQueueDestroy, &stub_zeCommandQueueDestroy);
        _api.replace(&intel_npu::ZeroApi::zeCommandListCreate, &stub_zeCommandListCreate);
        _api.replace(&intel_npu::ZeroApi::zeCommandListDestroy, &stub_zeCommandListDestroy);
        _api.replace(&intel_npu::ZeroApi::zeEventPoolCreate, &stub_zeEventPoolCreate);
        _api.replace(&intel_npu::ZeroApi::zeEventPoolDestroy, &stub_zeEventPoolDestroy);
        _api.replace(&intel_npu::ZeroApi::zeCommandQueueSetPriorityExt, &stub_zeCommandQueueSetPriorityExt);
        _api.replace(&intel_npu::ZeroApi::zeCommandQueueSetQosExt, &stub_zeCommandQueueSetQosExt);
        _api.replace(&intel_npu::ZeroApi::zeCommandQueueGetQosExt, &stub_zeCommandQueueGetQosExt);
        _api.replace(&intel_npu::ZeroApi::zeCommandListGetNextCommandIdExp, &stub_zeCommandListGetNextCommandIdExp);
        _api.replace(&intel_npu::ZeroApi::zeCommandListUpdateMutableCommandsExp,
                     &stub_zeCommandListUpdateMutableCommandsExp);
        gApi = ApiState{};

        driver = std::make_shared<StubDriver>(false);
        device = std::make_shared<StubDevice>(driver);
        context = std::make_shared<StubContext>(driver);
    }

    ze_context_handle_t contextHandle() const {
        return static_cast<ze_context_handle_t>(context->getHandle());
    }
    ze_device_handle_t deviceHandle() const {
        return static_cast<ze_device_handle_t>(device->getHandle());
    }

    std::shared_ptr<StubDriver> driver;
    std::shared_ptr<StubDevice> device;
    std::shared_ptr<StubContext> context;

private:
    ZeroApiOverride _api;
};

}  // namespace

// ---- paths that stop before level zero is called, they need no loader ----

TEST(ZeroWrappersNoApiTest, CommandQueueRejectsQosWhenTheDriverOfTheDeviceDoesNotSupportIt) {
    auto driver = std::make_shared<StubDriver>(false);
    auto device = std::make_shared<StubDevice>(driver);
    auto context = std::make_shared<StubContext>(driver);

    OV_EXPECT_THROW_HAS_SUBSTRING(CommandQueue(context, device, makeDesc(std::nullopt, ZE_COMMAND_QUEUE_QOS_EXT_HIGH)),
                                  ov::Exception,
                                  "The QoS property is not supported by the current Driver Version!");
}

TEST(ZeroWrappersNoApiTest, CommandQueueTakesTheCommandQueueTableFromTheDriverOfTheDevice) {
    auto driver = std::make_shared<StubDriver>(false);
    auto device = std::make_shared<StubDevice>(driver);
    auto context = std::make_shared<StubContext>(driver);

    EXPECT_ANY_THROW(CommandQueue(context, device, makeDesc(std::nullopt, ZE_COMMAND_QUEUE_QOS_EXT_HIGH)));

    EXPECT_EQ(driver->tables->commandQueueExtReads, 1);
}

// ---- CommandQueue ----

TEST_F(ZeroWrappersTest, CommandQueueIsCreatedOnTheContextAndTheDeviceWithTheOrdinalAndThePriority) {
    driver->setCommandQueueTable(&stubSetWorkloadType, ZE_MAKE_VERSION(1, 0));

    const CommandQueue queue(context, device, makeDesc());

    EXPECT_EQ(gApi.queueCreateCalls, 1);
    EXPECT_EQ(gApi.queueContext, contextHandle());
    EXPECT_EQ(gApi.queueDevice, deviceHandle());
    EXPECT_EQ(gApi.queueDesc.ordinal, kOrdinal);
    EXPECT_EQ(gApi.queueDesc.priority, ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH);
    EXPECT_TRUE(gApi.queueChain.empty());
    EXPECT_EQ(queue.handle(), kQueueHandle);
    EXPECT_EQ(queue.getZeroContext(), contextHandle());
}

TEST_F(ZeroWrappersTest, CommandQueueDestroysTheQueueWhenItIsDestroyed) {
    driver->setCommandQueueTable(&stubSetWorkloadType, ZE_MAKE_VERSION(1, 0));
    {
        const CommandQueue queue(context, device, makeDesc());
        EXPECT_EQ(gApi.queueDestroyCalls, 0);
    }

    EXPECT_EQ(gApi.queueDestroyCalls, 1);
    EXPECT_EQ(gApi.destroyedQueue, kQueueHandle);
}

TEST_F(ZeroWrappersTest, CommandQueueSetsTurboThroughTheFirstVersionOfTheExtension) {
    driver->setCommandQueueTable(&stubSetWorkloadType, ZE_MAKE_VERSION(1, 0));

    const CommandQueue queue(context, device, makeDesc(std::nullopt, std::nullopt, ZE_NPU_COMMAND_QUEUE_OPTION_TURBO));

    ASSERT_EQ(gApi.queueChain.size(), 1u);
    ASSERT_TRUE(gApi.turboDesc.has_value());
    EXPECT_TRUE(gApi.turboDesc->turbo);
    EXPECT_FALSE(gApi.optionsDesc.has_value());
}

TEST_F(ZeroWrappersTest, CommandQueueDoesNotSetTurboWhenTheOptionIsNotRequested) {
    driver->setCommandQueueTable(&stubSetWorkloadType, ZE_MAKE_VERSION(1, 0));

    const CommandQueue queue(context,
                             device,
                             makeDesc(std::nullopt, std::nullopt, ZE_NPU_COMMAND_QUEUE_OPTION_DEVICE_SYNC));

    // the first version of the extension knows only turbo, and it is a flag that is set from the options
    ASSERT_TRUE(gApi.turboDesc.has_value());
    EXPECT_FALSE(gApi.turboDesc->turbo);
}

TEST_F(ZeroWrappersTest, CommandQueuePassesAllTheOptionsThroughTheNewerVersionOfTheExtension) {
    driver->setCommandQueueTable(&stubSetWorkloadType, ZE_MAKE_VERSION(1, 1));
    const uint32_t options = ZE_NPU_COMMAND_QUEUE_OPTION_TURBO | ZE_NPU_COMMAND_QUEUE_OPTION_DEVICE_SYNC;

    const CommandQueue queue(context, device, makeDesc(std::nullopt, std::nullopt, options));

    ASSERT_EQ(gApi.queueChain.size(), 1u);
    ASSERT_TRUE(gApi.optionsDesc.has_value());
    EXPECT_EQ(static_cast<uint32_t>(gApi.optionsDesc->options), options);
    EXPECT_FALSE(gApi.turboDesc.has_value());
}

TEST_F(ZeroWrappersTest, CommandQueueDoesNotPassOptionsWhenTheDriverHasNoCommandQueueExtension) {
    driver->setCommandQueueTable(&stubSetWorkloadType, 0);

    const CommandQueue queue(context, device, makeDesc(std::nullopt, std::nullopt, ZE_NPU_COMMAND_QUEUE_OPTION_TURBO));

    EXPECT_EQ(gApi.queueCreateCalls, 1);
    EXPECT_TRUE(gApi.queueChain.empty());
}

TEST_F(ZeroWrappersTest, CommandQueuePassesTheQosAheadOfTheOptions) {
    auto qosDriver = std::make_shared<StubDriver>(true);
    qosDriver->setCommandQueueTable(&stubSetWorkloadType, ZE_MAKE_VERSION(1, 1));
    auto qosDevice = std::make_shared<StubDevice>(qosDriver);
    auto qosContext = std::make_shared<StubContext>(qosDriver);

    const CommandQueue queue(qosContext,
                             qosDevice,
                             makeDesc(std::nullopt, ZE_COMMAND_QUEUE_QOS_EXT_LOW, ZE_NPU_COMMAND_QUEUE_OPTION_TURBO));

    ASSERT_EQ(gApi.queueChain.size(), 2u);
    EXPECT_EQ(gApi.queueChain.front(), static_cast<ze_structure_type_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_QOS_EXT_DESC));
    ASSERT_TRUE(gApi.qosDesc.has_value());
    EXPECT_EQ(gApi.qosDesc->qos, ZE_COMMAND_QUEUE_QOS_EXT_LOW);
    EXPECT_TRUE(gApi.optionsDesc.has_value());
}

TEST_F(ZeroWrappersTest, CommandQueueSetsTheWorkloadTypeThroughTheTableRightAfterTheCreation) {
    driver->setCommandQueueTable(&stubSetWorkloadType, ZE_MAKE_VERSION(1, 0));

    const CommandQueue queue(context, device, makeDesc(ZE_WORKLOAD_TYPE_BACKGROUND));

    EXPECT_EQ(gApi.workloadCalls, 1);
    EXPECT_EQ(gApi.workloadQueue, kQueueHandle);
    EXPECT_EQ(gApi.workloadType, ZE_WORKLOAD_TYPE_BACKGROUND);
}

TEST_F(ZeroWrappersTest, CommandQueueIsDestroyedWhenTheWorkloadTypeCannotBeSet) {
    // the driver has no command queue extension, so the workload type is not supported
    driver->setCommandQueueTable(&stubSetWorkloadType, 0);

    EXPECT_ANY_THROW(CommandQueue(context, device, makeDesc(ZE_WORKLOAD_TYPE_BACKGROUND)));

    EXPECT_EQ(gApi.queueCreateCalls, 1);
    EXPECT_EQ(gApi.queueDestroyCalls, 1);
    EXPECT_EQ(gApi.destroyedQueue, kQueueHandle);
    EXPECT_EQ(gApi.workloadCalls, 0);
}

TEST_F(ZeroWrappersTest, CommandQueueSetsThePriorityOfTheQueueWhenTheDriverSupportsIt) {
    driver->setPrioritySupported(true);
    driver->setCommandQueueTable(&stubSetWorkloadType, ZE_MAKE_VERSION(1, 0));
    const CommandQueue queue(context, device, makeDesc());

    queue.setPriority(ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW);

    EXPECT_EQ(gApi.priorityCalls, 1);
    EXPECT_EQ(gApi.priorityQueue, kQueueHandle);
    EXPECT_EQ(gApi.priority, ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW);
}

TEST_F(ZeroWrappersTest, CommandQueueRejectsSettingThePriorityWhenTheDriverDoesNotSupportIt) {
    driver->setCommandQueueTable(&stubSetWorkloadType, ZE_MAKE_VERSION(1, 0));
    const CommandQueue queue(context, device, makeDesc());

    OV_EXPECT_THROW_HAS_SUBSTRING(queue.setPriority(ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW),
                                  ov::Exception,
                                  "The Priority property is not supported by the current Driver Version!");
    EXPECT_EQ(gApi.priorityCalls, 0);
}

TEST_F(ZeroWrappersTest, CommandQueueSetsTheQosOfTheQueueWhenTheDriverSupportsIt) {
    auto qosDriver = std::make_shared<StubDriver>(true);
    qosDriver->setCommandQueueTable(&stubSetWorkloadType, ZE_MAKE_VERSION(1, 0));
    const CommandQueue queue(std::make_shared<StubContext>(qosDriver),
                             std::make_shared<StubDevice>(qosDriver),
                             makeDesc());

    queue.setQos(ZE_COMMAND_QUEUE_QOS_EXT_LOW);

    EXPECT_EQ(gApi.qosSetCalls, 1);
    EXPECT_EQ(gApi.qosSetQueue, kQueueHandle);
    EXPECT_EQ(gApi.qosSetLevel, ZE_COMMAND_QUEUE_QOS_EXT_LOW);
}

TEST_F(ZeroWrappersTest, CommandQueueRejectsSettingTheQosWhenTheDriverDoesNotSupportIt) {
    driver->setCommandQueueTable(&stubSetWorkloadType, ZE_MAKE_VERSION(1, 0));
    const CommandQueue queue(context, device, makeDesc());

    OV_EXPECT_THROW_HAS_SUBSTRING(queue.setQos(ZE_COMMAND_QUEUE_QOS_EXT_LOW),
                                  ov::Exception,
                                  "The QoS property is not supported by the current Driver Version!");
    EXPECT_EQ(gApi.qosSetCalls, 0);
}

TEST_F(ZeroWrappersTest, CommandQueueReturnsTheQosTheDriverReports) {
    auto qosDriver = std::make_shared<StubDriver>(true);
    qosDriver->setCommandQueueTable(&stubSetWorkloadType, ZE_MAKE_VERSION(1, 0));
    const CommandQueue queue(std::make_shared<StubContext>(qosDriver),
                             std::make_shared<StubDevice>(qosDriver),
                             makeDesc());

    const auto properties = queue.getQos();

    EXPECT_EQ(gApi.qosGetCalls, 1);
    EXPECT_EQ(gApi.qosGetQueue, kQueueHandle);
    EXPECT_EQ(properties.stype, ZE_STRUCTURE_TYPE_COMMAND_QUEUE_QOS_EXT_PROPERTIES);
    EXPECT_EQ(properties.qos, kReportedQos);
    EXPECT_TRUE(properties.isOverridden);
}

TEST_F(ZeroWrappersTest, CommandQueueRejectsGettingTheQosWhenTheDriverDoesNotSupportIt) {
    driver->setCommandQueueTable(&stubSetWorkloadType, ZE_MAKE_VERSION(1, 0));
    const CommandQueue queue(context, device, makeDesc());

    OV_EXPECT_THROW_HAS_SUBSTRING(queue.getQos(),
                                  ov::Exception,
                                  "The QoS property is not supported by the current Driver Version!");
    EXPECT_EQ(gApi.qosGetCalls, 0);
}

// ---- CommandList ----

TEST_F(ZeroWrappersTest, CommandListIsCreatedOnTheContextAndTheDeviceWithTheOrdinal) {
    const CommandList list(context, device);

    EXPECT_EQ(gApi.listCreateCalls, 1);
    EXPECT_EQ(gApi.listContext, contextHandle());
    EXPECT_EQ(gApi.listDevice, deviceHandle());
    EXPECT_EQ(gApi.listOrdinal, kOrdinal);
    EXPECT_EQ(list.handle(), kListHandle);
}

TEST_F(ZeroWrappersTest, CommandListDestroysTheListWhenItIsDestroyed) {
    {
        const CommandList list(context, device);
        EXPECT_EQ(gApi.listDestroyCalls, 0);
    }

    EXPECT_EQ(gApi.listDestroyCalls, 1);
    EXPECT_EQ(gApi.destroyedList, kListHandle);
}

TEST_F(ZeroWrappersTest, CommandListDoesNotAskForACommandIdWhenTheDriverHasNoMutableCommandListExtension) {
    driver->setMutableCommandListExtVersion(0);

    const CommandList list(context, device);

    EXPECT_TRUE(gApi.commandIdFlags.empty());
}

TEST_F(ZeroWrappersTest, CommandListAsksForTheCommandIdOfTheGraphArgumentsWithTheNewerExtension) {
    driver->setMutableCommandListExtVersion(ZE_MAKE_VERSION(1, 1));

    const CommandList list(context, device);

    ASSERT_EQ(gApi.commandIdFlags.size(), 1u);
    EXPECT_EQ(gApi.commandIdFlags.front(), static_cast<uint32_t>(ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENTS));
    EXPECT_EQ(gApi.commandIdList, kListHandle);
}

TEST_F(ZeroWrappersTest, CommandListAsksForTheDeprecatedFlagWithTheFirstVersionOfTheExtension) {
    driver->setMutableCommandListExtVersion(ZE_MAKE_VERSION(1, 0));

    const CommandList list(context, device);

    ASSERT_EQ(gApi.commandIdFlags.size(), 1u);
    EXPECT_EQ(gApi.commandIdFlags.front(),
              static_cast<uint32_t>(ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENT_DEPRECATED));
}

TEST_F(ZeroWrappersTest, CommandListAsksAgainWithTheDeprecatedFlagWhenTheDriverRejectsTheNewOne) {
    driver->setMutableCommandListExtVersion(ZE_MAKE_VERSION(1, 1));
    gApi.commandIdRejectsGraphArguments = true;

    const CommandList list(context, device);

    ASSERT_EQ(gApi.commandIdFlags.size(), 2u);
    EXPECT_EQ(gApi.commandIdFlags.front(), static_cast<uint32_t>(ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENTS));
    EXPECT_EQ(gApi.commandIdFlags.back(), static_cast<uint32_t>(ZE_MUTABLE_COMMAND_EXP_FLAG_GRAPH_ARGUMENT_DEPRECATED));
    EXPECT_EQ(gApi.listDestroyCalls, 0);
}

TEST_F(ZeroWrappersTest, CommandListIsDestroyedWhenTheCommandIdCannotBeGot) {
    driver->setMutableCommandListExtVersion(ZE_MAKE_VERSION(1, 1));
    gApi.commandIdResult = ZE_RESULT_ERROR_UNKNOWN;

    EXPECT_ANY_THROW(CommandList(context, device));

    EXPECT_EQ(gApi.listCreateCalls, 1);
    EXPECT_EQ(gApi.listDestroyCalls, 1);
    EXPECT_EQ(gApi.destroyedList, kListHandle);
}

TEST_F(ZeroWrappersTest, CommandListUpdatesTheGraphArgumentOfTheCommandIdItGot) {
    driver->setMutableCommandListExtVersion(ZE_MAKE_VERSION(1, 1));
    const CommandList list(context, device);
    int value = 0;

    list.updateMutableCommandList(2, &value);

    EXPECT_EQ(gApi.updateCalls, 1);
    EXPECT_EQ(gApi.updateList, kListHandle);
    EXPECT_EQ(gApi.updateStype, ZE_STRUCTURE_TYPE_MUTABLE_GRAPH_ARGUMENT_EXP_DESC);
    EXPECT_EQ(gApi.updateCommandId, kCommandId);
    EXPECT_EQ(gApi.updateArgIndex, 2u);
    EXPECT_EQ(gApi.updateArgValue, &value);
    EXPECT_FALSE(gApi.updateStrides.has_value());
}

TEST_F(ZeroWrappersTest, CommandListUpdatesTheArgumentWithTheDeprecatedStructureForOlderApiVersionsOfTheDriver) {
    driver->setApiVersion(ZE_MAKE_VERSION(1, 10));
    driver->setMutableCommandListExtVersion(ZE_MAKE_VERSION(1, 0));
    const CommandList list(context, device);
    int value = 0;

    list.updateMutableCommandList(0, &value);

    EXPECT_EQ(gApi.updateStype,
              static_cast<ze_structure_type_t>(ZE_STRUCTURE_TYPE_MUTABLE_GRAPH_ARGUMENT_EXP_DESC_DEPRECATED));
}

TEST_F(ZeroWrappersTest, CommandListPassesTheStridesWhenTheGraphExtensionSupportsThem) {
    driver->setMutableCommandListExtVersion(ZE_MAKE_VERSION(1, 1));
    driver->setGraphTable(ZE_MAKE_VERSION(1, 15));
    const CommandList list(context, device);
    int value = 0;

    list.updateMutableCommandListWithStrides(1, &value, {4, 8});

    EXPECT_EQ(gApi.updateCalls, 1);
    EXPECT_EQ(gApi.updateArgIndex, 1u);
    ASSERT_TRUE(gApi.updateStrides.has_value());
    EXPECT_EQ(gApi.updateStrides->stype, ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_STRIDES);
    EXPECT_EQ(gApi.updateStrides->userStrides[0], 4u);
    EXPECT_EQ(gApi.updateStrides->userStrides[1], 8u);
}

TEST_F(ZeroWrappersTest, CommandListDoesNotPassStridesWhenThereAreNone) {
    driver->setMutableCommandListExtVersion(ZE_MAKE_VERSION(1, 1));
    driver->setGraphTable(ZE_MAKE_VERSION(1, 15));
    const CommandList list(context, device);
    int value = 0;

    list.updateMutableCommandListWithStrides(1, &value, {});

    EXPECT_EQ(gApi.updateCalls, 1);
    EXPECT_FALSE(gApi.updateStrides.has_value());
}

TEST_F(ZeroWrappersTest, CommandListRejectsStridesWhenTheGraphExtensionIsTooOld) {
    driver->setMutableCommandListExtVersion(ZE_MAKE_VERSION(1, 1));
    driver->setGraphTable(ZE_MAKE_VERSION(1, 14));
    const CommandList list(context, device);
    int value = 0;

    OV_EXPECT_THROW_HAS_SUBSTRING(list.updateMutableCommandListWithStrides(1, &value, {4, 8}),
                                  ov::Exception,
                                  "Strides are not supported by the current driver version.");
    EXPECT_EQ(gApi.updateCalls, 0);
}

// ---- EventPool ----

TEST_F(ZeroWrappersTest, EventPoolIsCreatedForTheDeviceWithTheRequestedNumberOfEvents) {
    const EventPool pool(context, device, 5);

    EXPECT_EQ(gApi.poolCreateCalls, 1);
    EXPECT_EQ(gApi.poolContext, contextHandle());
    EXPECT_EQ(gApi.poolCount, 5u);
    EXPECT_EQ(gApi.poolDeviceCount, 1u);
    EXPECT_EQ(gApi.poolDevice, deviceHandle());
    EXPECT_EQ(pool.handle(), kPoolHandle);
    EXPECT_EQ(pool.getZeroContext(), contextHandle());
}

TEST_F(ZeroWrappersTest, EventPoolDestroysThePoolWhenItIsDestroyed) {
    {
        const EventPool pool(context, device, 1);
        EXPECT_EQ(gApi.poolDestroyCalls, 0);
    }

    EXPECT_EQ(gApi.poolDestroyCalls, 1);
    EXPECT_EQ(gApi.destroyedPool, kPoolHandle);
}

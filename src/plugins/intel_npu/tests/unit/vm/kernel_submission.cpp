#include <gtest/gtest.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include "kernel_execution.hpp"
#include "recording.hpp"

namespace intel_npu::vm {
namespace {
struct SubmissionTrace {
    std::array<int, 5> events{};
    std::vector<ze_event_handle_t> signals;
    std::vector<ze_event_handle_t> waitsFor;
    size_t created = 0;
    std::vector<ze_command_list_handle_t> closed;
    std::vector<ze_command_list_handle_t> submitted;
    int resets = 0;
    int waits = 0;
    ze_result_t submitResult = ZE_RESULT_SUCCESS;
    ze_result_t syncResult = ZE_RESULT_SUCCESS;
};

class SubmissionContext : public ExecutionContext {
public:
    using ExecutionContext::forceCommandListRecording;

    npu_vm_runtime_execute_params2_t params{};
    SubmissionTrace trace;
    std::array<SubmissionTrace, 2> lists;
    std::array<int, 2> tokens{};

    void configure(ov::ZeroApi& api) {
        _levelZeroDdiTable = &api;
        _executeParamsV2 = &params;
        _hostSyncFence = reinterpret_cast<ze_fence_handle_t>(&trace);
        _commandQueue = reinterpret_cast<ze_command_queue_handle_t>(&trace);
        _internalHostSyncObjectType = HostSyncOjbectType::FENCE;
        api.zeFenceDestroy = [](ze_fence_handle_t) { return ZE_RESULT_SUCCESS; };
        api.zeFenceReset = [](ze_fence_handle_t fence) {
            ++reinterpret_cast<SubmissionTrace*>(fence)->resets;
            return ZE_RESULT_SUCCESS;
        };
        api.zeFenceHostSynchronize = [](ze_fence_handle_t fence, uint64_t timeout) {
            EXPECT_EQ(timeout, UINT64_MAX);
            auto& calls = *reinterpret_cast<SubmissionTrace*>(fence);
            ++calls.waits;
            return calls.syncResult;
        };
        api.zeCommandQueueExecuteCommandLists = [](ze_command_queue_handle_t queue,
                                                   uint32_t count,
                                                   ze_command_list_handle_t* lists,
                                                   ze_fence_handle_t fence) {
            auto& calls = *reinterpret_cast<SubmissionTrace*>(queue);
            EXPECT_EQ(reinterpret_cast<SubmissionTrace*>(fence), &calls);
            calls.submitted.assign(lists, lists + count);
            return calls.submitResult;
        };
        api.zeCommandListClose = [](ze_command_list_handle_t list) {
            reinterpret_cast<SubmissionTrace*>(list)->closed.push_back(list);
            return ZE_RESULT_SUCCESS;
        };
    }

    void preparePool(bool events) {
        auto& api = *_levelZeroDdiTable;
        _concurrentJobCount = 2;
        _cmdListCount = 2;
        auto handle = reinterpret_cast<ze_context_handle_t>(this);
        api.zeCommandListCreate = [](ze_context_handle_t ctx, ze_device_handle_t, const ze_command_list_desc_t*,
                                     ze_command_list_handle_t* list) {
            auto& owner = *reinterpret_cast<SubmissionContext*>(ctx);
            *list = reinterpret_cast<ze_command_list_handle_t>(&owner.lists.at(owner.trace.created++));
            return ZE_RESULT_SUCCESS;
        };
        api.zeCommandListDestroy = [](ze_command_list_handle_t) { return ZE_RESULT_SUCCESS; };
        ASSERT_EQ(_cmdListPool.initialize(handle, nullptr, 2, 0, 2, false, _executionMode, &api), ZE_RESULT_SUCCESS);
        if (!events) {
            return;
        }
        _hostSyncFence = nullptr;
        _internalHostSyncObjectType = HostSyncOjbectType::EVENT;
        api.zeEventPoolCreate = [](ze_context_handle_t ctx, const ze_event_pool_desc_t*, uint32_t,
                                   ze_device_handle_t*, ze_event_pool_handle_t* pool) {
            *pool = reinterpret_cast<ze_event_pool_handle_t>(ctx);
            return ZE_RESULT_SUCCESS;
        };
        api.zeEventCreate = [](ze_event_pool_handle_t pool, const ze_event_desc_t* desc, ze_event_handle_t* event) {
            auto& owner = *reinterpret_cast<SubmissionContext*>(pool);
            *event = reinterpret_cast<ze_event_handle_t>(&owner.trace.events.at(desc->index));
            return ZE_RESULT_SUCCESS;
        };
        api.zeEventDestroy = [](ze_event_handle_t) { return ZE_RESULT_SUCCESS; };
        api.zeEventPoolDestroy = [](ze_event_pool_handle_t) { return ZE_RESULT_SUCCESS; };
        api.zeCommandListAppendBarrier = [](ze_command_list_handle_t list, ze_event_handle_t signal,
                                            uint32_t count, ze_event_handle_t* waits) {
            auto& calls = *reinterpret_cast<SubmissionTrace*>(list);
            calls.signals.push_back(signal);
            if (count) {
                calls.waitsFor.assign(waits, waits + count);
            }
            return ZE_RESULT_SUCCESS;
        };
        ASSERT_EQ(_eventPool.initialize(nullptr, handle, 2, _executionMode, false, true, _batchMode, 2, &api),
                  ZE_RESULT_SUCCESS);
        ASSERT_TRUE(_eventPool.getHostSyncEvent(_hostSyncEvent));
        ASSERT_EQ(_eventPool.resetEvents(), ZE_RESULT_SUCCESS);
    }

    void record(uint32_t count) {
        _cmdListPool.reset();
        for (uint32_t index = 0; index < count; ++index) {
            auto list = reinterpret_cast<ze_command_list_handle_t>(&tokens.at(index));
            ASSERT_TRUE(_cmdListPool.appendRecordedCmdLists(&list, 1));
        }
    }
};

class KernelSubmissionTest : public testing::Test {
protected:
    std::unique_ptr<ov::ZeroApi> api;
    SubmissionContext context;

    void SetUp() override {
        try {
            api = std::make_unique<ov::ZeroApi>();
        } catch (const std::runtime_error& error) {
            GTEST_SKIP() << "Level Zero loader unavailable: " << error.what();
        }
        context.configure(*api);
    }
};

TEST_F(KernelSubmissionTest, PrepareSingleListClosesExactlyOncePerRound) {
    auto list = reinterpret_cast<ze_command_list_handle_t>(&context.trace);
    for (size_t round = 1; round <= 2; ++round) {
        uint32_t count = 0;
        ASSERT_EQ(context.prepareSubmission(list, true, count), ZE_RESULT_SUCCESS);
        EXPECT_EQ(count, 1u);
        ASSERT_EQ(context.trace.closed.size(), round);
        EXPECT_EQ(context.trace.closed.back(), list);
    }
}

TEST_F(KernelSubmissionTest, FenceGroupForgetsPreviouslyUsedLists) {
    ASSERT_NO_FATAL_FAILURE(context.preparePool(false));
    auto first = context.getCmdList(0);
    auto second = context.getCmdList(0);
    ASSERT_NE(first, second);
    uint32_t count = 0;
    ASSERT_EQ(context.prepareSubmission(nullptr, true, count), ZE_RESULT_SUCCESS);
    EXPECT_EQ(count, 2u);
    EXPECT_EQ(context.lists[0].closed, std::vector<ze_command_list_handle_t>{first});
    EXPECT_EQ(context.lists[1].closed, std::vector<ze_command_list_handle_t>{second});
    ASSERT_EQ(context.reset(), ZE_RESULT_SUCCESS);
    EXPECT_EQ(context.getCmdList(0), first);
    ASSERT_EQ(context.prepareSubmission(nullptr, true, count), ZE_RESULT_SUCCESS);
    EXPECT_EQ(count, 1u);
}

TEST_F(KernelSubmissionTest, HostEventWaitsForBothProducers) {
    ASSERT_NO_FATAL_FAILURE(context.preparePool(true));
    ASSERT_NE(context.getCmdList(0), nullptr);
    ASSERT_NE(context.getCmdList(0), nullptr);
    uint32_t count = 0;
    ASSERT_EQ(context.prepareSubmission(nullptr, true, count), ZE_RESULT_SUCCESS);
    ASSERT_EQ(count, 2u);
    const auto& first = context.lists[0];
    const auto& second = context.lists[1];
    ASSERT_EQ(first.signals.size(), 2u);
    ASSERT_EQ(second.signals.size(), 1u);
    EXPECT_NE(first.signals.front(), second.signals.front());
    EXPECT_EQ(first.signals.back(), context.getHostSyncEvent());
    EXPECT_EQ(first.waitsFor, (std::vector<ze_event_handle_t>{first.signals.front(), second.signals.front()}));
}

TEST_F(KernelSubmissionTest, ReplayResetsFenceAndWaitsForEachSubmission) {
    context.record(2);
    for (int round = 1; round <= 3; ++round) {
        if (round == 3) {
            context.record(1);
        }
        ASSERT_EQ(context.submitRecordedCmdLists(), ZE_RESULT_SUCCESS);
        EXPECT_EQ(context.trace.resets, round);
        ASSERT_EQ(context.trace.submitted.size(), round == 3 ? 1u : 2u);
        EXPECT_EQ(context.trace.submitted.front(), reinterpret_cast<ze_command_list_handle_t>(&context.tokens[0]));
        ASSERT_EQ(context.hostSync(), ZE_RESULT_SUCCESS);
        EXPECT_EQ(context.trace.waits, round);
    }
}

TEST_F(KernelSubmissionTest, FailedSubmissionPropagatesWithoutWaiting) {
    context.record(1);
    context.trace.submitResult = ZE_RESULT_ERROR_DEVICE_LOST;
    EXPECT_EQ(context.submitRecordedCmdLists(), ZE_RESULT_ERROR_DEVICE_LOST);
    EXPECT_EQ(context.trace.waits, 0);
    context.trace.submitResult = ZE_RESULT_SUCCESS;
    ASSERT_EQ(context.submitRecordedCmdLists(), ZE_RESULT_SUCCESS);
    EXPECT_EQ(context.hostSync(), ZE_RESULT_SUCCESS);
    EXPECT_EQ(context.trace.waits, 1);
}

TEST_F(KernelSubmissionTest, ForceRecordingOnReusableMode) {
    ASSERT_NO_FATAL_FAILURE(context.preparePool(false));
    ASSERT_TRUE(context.initialize(1, 0, 1, false, npu_vm_batch_mode_none, 1));
    context.trace.created = 0;
    api->zeFenceCreate = [](ze_command_queue_handle_t queue, const ze_fence_desc_t*, ze_fence_handle_t* fence) {
        *fence = reinterpret_cast<ze_fence_handle_t>(queue);
        return ZE_RESULT_SUCCESS;
    };
    ze_graph_dditable_ext_t graph{};
    ASSERT_EQ(context.initializeExecutionObjects(reinterpret_cast<ze_context_handle_t>(&context),
                                                  reinterpret_cast<ze_device_handle_t>(&context),
                                                  reinterpret_cast<ze_command_queue_handle_t>(&context.trace),
                                                  &graph, nullptr, false), ZE_RESULT_SUCCESS);
    const auto fence = context.getHostSyncFence();
    ASSERT_NE(fence, nullptr);
#if defined(NPU_PLUGIN_DEVELOPER_BUILD)
    const auto* force = std::getenv("NPU_VM_RUNTIME_FORCE_CMD_LIST_RECORDING");
    if (force && std::strcmp(force, "YES") == 0) {
        EXPECT_FALSE(context.isRecordedCmdListReusable());
    }
#else
    ASSERT_TRUE(context.isRecordedCmdListReusable());
    EXPECT_FALSE(recordingRequired(context.isRecordedCmdListReusable(), context.params));
#endif
    context.forceCommandListRecording();
    EXPECT_EQ(context.getHostSyncFence(), fence);
    EXPECT_FALSE(context.isRecordedCmdListReusable());
    for (int round = 0; round < 2; ++round) {
        EXPECT_TRUE(recordingRequired(context.isRecordedCmdListReusable(), context.params));
    }
}

TEST_F(KernelSubmissionTest, HostSyncPropagatesFenceFailure) {
    context.trace.syncResult = ZE_RESULT_ERROR_DEVICE_LOST;
    EXPECT_EQ(context.hostSync(), ZE_RESULT_ERROR_DEVICE_LOST);
    EXPECT_EQ(context.trace.waits, 1);
}
}  // namespace
}  // namespace intel_npu::vm
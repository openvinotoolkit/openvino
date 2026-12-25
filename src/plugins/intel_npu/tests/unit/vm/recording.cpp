#include <gtest/gtest.h>

#include <array>
#include <future>

#include "recording.hpp"

namespace intel_npu::vm {
namespace {
struct RecordingState {
    std::array<MemRef, 4> refs{MemRef(0), MemRef(0), MemRef(0), MemRef(0)};
    std::array<npu_vm_runtime_mem_ref_handle_t, 4> handles{};
    std::array<int, 4> data{1, 2, 0, 0};
    npu_vm_runtime_execute_params2_t params{};
    int resets = 0;
    int records = 0;
    int replays = 0;
    npu_vm_result resetResult = NPU_VM_SUCCESS;
    npu_vm_result recordResult = NPU_VM_SUCCESS;
    npu_vm_result replayResult = NPU_VM_SUCCESS;
    const int* source = nullptr;
    int* destination = nullptr;

    void bind(size_t index, int& value) {
        ASSERT_EQ(npuVMRuntimeSetMemRef(handles[index], &value, &value, 0, nullptr, nullptr, 0),
                  NPU_VM_RUNTIME_RESULT_SUCCESS);
    }

    void initialize() {
        for (size_t index = 0; index < refs.size(); ++index) {
            handles[index] = reinterpret_cast<npu_vm_runtime_mem_ref_handle_t>(&refs[index]);
            ASSERT_NO_FATAL_FAILURE(bind(index, data[index]));
        }
        params.pInputs = handles.data();
        params.numOfInputs = 2;
        params.pOutputs = handles.data() + 2;
        params.numOfOutputs = 2;
    }

    npu_vm_runtime_result_t runLists(bool reusable = true) {
        return executeCommandLists(
            params, recordingRequired(reusable, params), false,
            [this] {
                ++resets;
                return resetResult;
            },
            [this] {
                ++records;
                if (recordResult != NPU_VM_SUCCESS) {
                    return recordResult;
                }
                source = static_cast<const int*>(refs[1].data);
                destination = static_cast<int*>(const_cast<void*>(refs[3].data));
                *destination = *source;
                return NPU_VM_SUCCESS;
            },
            [this] {
                ++replays;
                if (replayResult != NPU_VM_SUCCESS) {
                    return replayResult;
                }
                if (!destination || !source) {
                    return NPU_VM_ERROR_UNKNOWN;
                }
                *destination = *source;
                return NPU_VM_SUCCESS;
            });
    }
};

class VMRecordingTest : public testing::Test, protected RecordingState {
protected:
    void SetUp() override {
        initialize();
    }
};

TEST_F(VMRecordingTest, ConcurrentRequestsAlternateRecordingAndReplay) {
    RecordingState sibling;
    ASSERT_NO_FATAL_FAILURE(sibling.initialize());
    ASSERT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    ASSERT_EQ(sibling.runLists(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    int left = 13;
    int right = 21;
    ASSERT_NO_FATAL_FAILURE(bind(1, left));
    sibling.data[1] = 34;
    auto runBoth = [&] {
        auto other = std::async(std::launch::async, [&] { return sibling.runLists(); });
        EXPECT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_SUCCESS);
        EXPECT_EQ(other.get(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    };
    runBoth();
    EXPECT_EQ(data[3], left);
    EXPECT_EQ(sibling.data[3], 34);
    EXPECT_EQ(records, 2);
    EXPECT_EQ(replays, 0);
    EXPECT_EQ(sibling.records, 1);
    EXPECT_EQ(sibling.replays, 1);
    left = 55;
    ASSERT_NO_FATAL_FAILURE(sibling.bind(1, right));
    runBoth();
    EXPECT_EQ(data[3], 55);
    EXPECT_EQ(sibling.data[3], right);
    EXPECT_EQ(records, 2);
    EXPECT_EQ(replays, 1);
    EXPECT_EQ(sibling.records, 2);
    EXPECT_EQ(sibling.replays, 1);
}

TEST_F(VMRecordingTest, FirstRecordThenReplayClearsAllDescriptors) {
    ASSERT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    for (const auto& ref : refs) {
        EXPECT_EQ(ref.dirtyFlags, 0u);
    }
    data[1] = 7;
    ASSERT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(data[3], 7);
    EXPECT_EQ(resets, 1);
    EXPECT_EQ(records, 1);
    EXPECT_EQ(replays, 1);
}

TEST_F(VMRecordingTest, OnlySecondInputChanged) {
    ASSERT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    int replacement = 42;
    bind(1, replacement);
    ASSERT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(data[3], replacement);
    EXPECT_EQ(records, 2);
    EXPECT_EQ(replays, 0);
}

TEST_F(VMRecordingTest, OnlySecondOutputChangedThenReused) {
    ASSERT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    int replacement = 0;
    bind(3, replacement);
    data[3] = -1;
    ASSERT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(replacement, data[1]);
    data[1] = 11;
    ASSERT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(replacement, 11);
    EXPECT_EQ(data[3], -1);
    EXPECT_EQ(records, 2);
    EXPECT_EQ(replays, 1);
}

TEST_F(VMRecordingTest, RecordingFailurePreservesEveryDirtyFlag) {
    const auto before = refs;
    recordResult = NPU_VM_ERROR_INFERENCE_FAILED;
    EXPECT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN);
    for (size_t index = 0; index < refs.size(); ++index) {
        ASSERT_NE(before[index].dirtyFlags, 0u);
        EXPECT_EQ(refs[index].dirtyFlags, before[index].dirtyFlags);
    }
    EXPECT_EQ(data[3], 0);
    EXPECT_EQ(replays, 0);
}

TEST_F(VMRecordingTest, RetryRecordsBeforeReplaying) {
    recordResult = NPU_VM_ERROR_INFERENCE_FAILED;
    ASSERT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN);
    recordResult = NPU_VM_SUCCESS;
    ASSERT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(data[3], data[1]);
    EXPECT_EQ(records, 2);
    EXPECT_EQ(replays, 0);
    data[1] = 21;
    ASSERT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    EXPECT_EQ(data[3], 21);
    EXPECT_EQ(records, 2);
    EXPECT_EQ(replays, 1);
}

TEST_F(VMRecordingTest, FailedReplayDoesNotReportStaleOutputAsSuccess) {
    ASSERT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_SUCCESS);
    data[1] = 13;
    replayResult = NPU_VM_ERROR_UNKNOWN;
    EXPECT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN);
    EXPECT_NE(data[3], data[1]);
    EXPECT_EQ(records, 1);
    EXPECT_EQ(replays, 1);
}

TEST_F(VMRecordingTest, ResetFailureStopsBeforeRecording) {
    resetResult = NPU_VM_ERROR_UNKNOWN;
    ASSERT_EQ(runLists(), NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN);
    EXPECT_EQ(resets, 1);
    EXPECT_EQ(records, 0);
    EXPECT_EQ(replays, 0);
    EXPECT_TRUE(recordingRequired(true, params));
}

TEST_F(VMRecordingTest, NonReusableAlwaysRecords) {
    for (int round = 0; round < 3; ++round) {
        ASSERT_EQ(runLists(false), NPU_VM_RUNTIME_RESULT_SUCCESS);
    }
    EXPECT_EQ(resets, 3);
    EXPECT_EQ(records, 3);
    EXPECT_EQ(replays, 0);
}
}  // namespace
}  // namespace intel_npu::vm
// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "openvino/runtime/threading/executor_manager.hpp"

using namespace ::testing;

TEST(ExecutorManagerTests, canCreateSingleExecutorManager) {
    auto executorManager1 = ov::threading::executor_manager();

    auto executorManager2 = ov::threading::executor_manager();

    ASSERT_EQ(executorManager1, executorManager2);
}

TEST(ExecutorManagerTests, createDifferentExecutorsForDifferentDevices) {
    auto executorMgr = ov::threading::executor_manager();
    auto executor1 = executorMgr->get_executor("CPU");
    auto executor2 = executorMgr->get_executor("GPU");

    ASSERT_NE(executor1, executor2);
    ASSERT_EQ(2, executorMgr->get_executors_number());
}

TEST(ExecutorManagerTests, returnTheSameExecutorForTheSameDevice) {
    auto executorMgr = ov::threading::executor_manager();
    auto executor1 = executorMgr->get_executor("CPU");
    auto executor2 = executorMgr->get_executor("GPU");

    auto executor = executorMgr->get_executor("GPU");

    ASSERT_EQ(executor, executor2);
    ASSERT_EQ(2, executorMgr->get_executors_number());
}

namespace {
ov::threading::IStreamsExecutor::Config make_config(bool numa_binding) {
    return ov::threading::IStreamsExecutor::Config{"CPUStreamsExecutor",
                                                   1,
                                                   1,
                                                   ov::hint::SchedulingCoreType::ANY_CORE,
                                                   false,
                                                   false,
                                                   true,
                                                   {},
                                                   {},
                                                   true,
                                                   numa_binding};
}
}  // namespace

TEST(ExecutorManagerTests, namedExecutorIsSharedAcrossNumaBindingPolicies) {
    auto manager = ov::threading::executor_manager();
    for (bool first_binding : {false, true}) {
        manager->clear();
        auto first = manager->get_executor("CPU", make_config(first_binding));
        EXPECT_EQ(first, manager->get_executor("CPU", make_config(!first_binding)));
    }
}

TEST(ExecutorManagerTests, idleExecutorReuseRespectsCpuNumaBinding) {
    auto manager = ov::threading::executor_manager();
    for (bool first_binding : {false, true}) {
        manager->clear();
        std::weak_ptr<ov::threading::IStreamsExecutor> first =
            manager->get_idle_cpu_streams_executor(make_config(first_binding));
        auto different = manager->get_idle_cpu_streams_executor(make_config(!first_binding));
        EXPECT_NE(first.lock(), different);
        auto same = manager->get_idle_cpu_streams_executor(make_config(first_binding));
        EXPECT_EQ(first.lock(), same);
    }
}

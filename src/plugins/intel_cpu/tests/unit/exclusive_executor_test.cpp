// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <atomic>
#include <chrono>
#include <future>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "exclusive_executor.hpp"
#include "openvino/runtime/threading/cpu_streams_executor.hpp"

using ov::threading::CPUStreamsExecutor;
using ov::threading::IStreamsExecutor;

TEST(ExclusiveExecutor, SerializesRequestsUsingTheirOwnStreams) {
    auto config = [](const char* name, bool binding) {
        return IStreamsExecutor::Config{name, 1, 1, ov::hint::SchedulingCoreType::ANY_CORE,
                                        false, false, true, {}, {}, true, binding};
    };
    auto queue = std::make_shared<CPUStreamsExecutor>(config("queue", false));
    auto bound = std::make_shared<CPUStreamsExecutor>(config("bound", true));
    auto unbound = std::make_shared<CPUStreamsExecutor>(config("unbound", false));
    ov::intel_cpu::ExclusiveExecutor bound_executor(queue, bound);
    ov::intel_cpu::ExclusiveExecutor unbound_executor(queue, unbound);

    std::atomic<int> active{0};
    std::atomic<int> overlaps{0};
    std::vector<std::future<int>> results;
    std::vector<std::thread> submitters;
    for (int i = 0; i < 24; ++i) {
        auto promise = std::make_shared<std::promise<int>>();
        results.push_back(promise->get_future());
        auto stream = i % 2 ? bound : unbound;
        auto task = [&, stream, promise] {
            if (active.fetch_add(1) != 0) {
                ++overlaps;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            auto node = stream->get_numa_node_id();
            --active;
            promise->set_value(node);
        };
        auto& executor = i % 2 ? bound_executor : unbound_executor;
        submitters.emplace_back([&executor, task = std::move(task)]() mutable {
            executor.run(std::move(task));
        });
    }
    for (auto& submitter : submitters) {
        submitter.join();
    }
    for (size_t i = 0; i < results.size(); ++i) {
        ASSERT_EQ(results[i].wait_for(std::chrono::seconds(10)), std::future_status::ready);
        auto node = results[i].get();
        if (i % 2 == 0) {
            EXPECT_EQ(node, -1);
        }
    }
    EXPECT_EQ(overlaps.load(), 0);
}

TEST(ExclusiveExecutor, ContinuesAfterTaskException) {
    IStreamsExecutor::Config config{"queue", 1, 1};
    auto queue = std::make_shared<CPUStreamsExecutor>(config);
    auto streams = std::make_shared<CPUStreamsExecutor>(config);
    ov::intel_cpu::ExclusiveExecutor executor(queue, streams);

    auto failure = std::make_shared<std::packaged_task<void()>>([] {
        throw std::runtime_error("inference failed");
    });
    auto failure_result = failure->get_future();
    auto success = std::make_shared<std::packaged_task<void()>>([] {});
    auto success_result = success->get_future();
    executor.run([failure] { (*failure)(); });
    executor.run([success] { (*success)(); });

    ASSERT_EQ(failure_result.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    EXPECT_THROW(failure_result.get(), std::runtime_error);
    ASSERT_EQ(success_result.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    EXPECT_NO_THROW(success_result.get());
}

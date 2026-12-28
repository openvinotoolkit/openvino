// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "rank_workers.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <future>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "common_test_utils/test_assertions.hpp"

namespace ov::mp {
namespace {

using ::testing::HasSubstr;

TEST(RankWorkersTest, RunsEveryRankOnAThreadOfItsOwn) {
    RankWorkers workers(4);
    std::vector<std::thread::id> threads(4);
    workers.run([&](size_t rank) {
        threads[rank] = std::this_thread::get_id();
    });
    const std::set<std::thread::id> distinct(threads.begin(), threads.end());
    EXPECT_EQ(distinct.size(), threads.size());
    EXPECT_EQ(distinct.count(std::this_thread::get_id()), 0u);
}

// A failed call still waits for every rank, and of several failures it rethrows the lowest rank's, also when a
// higher rank failed first: the failures of a rank's peers carry its reason.
TEST(RankWorkersTest, WaitsForEveryRankAndRethrowsTheLowestRanksFailure) {
    RankWorkers workers(3);
    std::promise<void> release_rank0;
    std::promise<void> rank2_failing;
    auto rank0_may_finish = release_rank0.get_future();
    auto rank2_failed = rank2_failing.get_future();
    std::atomic<bool> rank0_finished{false};
    auto call = std::async(std::launch::async, [&] {
        workers.run([&](size_t rank) {
            if (rank == 0) {
                rank0_may_finish.wait();
                rank0_finished = true;
            } else if (rank == 1) {
                rank2_failed.wait();
                throw std::runtime_error("rank 1 failed");
            } else {
                rank2_failing.set_value();
                throw std::runtime_error("rank 2 failed");
            }
        });
    });
    EXPECT_EQ(call.wait_for(std::chrono::milliseconds{100}), std::future_status::timeout)
        << "the call returned before rank 0 finished";
    release_rank0.set_value();
    OV_EXPECT_THROW(call.get(), std::runtime_error, HasSubstr("rank 1 failed"));
    EXPECT_TRUE(rank0_finished);

    std::atomic<size_t> calls{0};
    workers.run([&](size_t) {
        ++calls;
    });
    EXPECT_EQ(calls, 3u);
}

}  // namespace
}  // namespace ov::mp

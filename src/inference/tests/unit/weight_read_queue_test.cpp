// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/util/weight_read_queue.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "common_test_utils/common_utils.hpp"

namespace ov::test {

using ov::util::WeightFileReader;
using ov::util::WeightReadQueue;

namespace {

constexpr size_t file_bytes = 3 * 1024 * 1024 + 123;
constexpr size_t request_bytes = 256 * 1024;

char pattern(size_t index) {
    return static_cast<char>(index % 251u);
}

struct Range {
    size_t offset;
    size_t bytes;
};

}  // namespace

class WeightReadQueueTest : public ::testing::TestWithParam<WeightFileReader::Mode> {
protected:
    std::filesystem::path m_path;

    void SetUp() override {
        m_path = ov::test::utils::generateTestFilePrefix() + "_weight_queue.bin";
        std::vector<char> data(file_bytes);
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = pattern(i);
        }
        std::ofstream output(m_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(output.is_open()) << "Cannot create " << m_path;
        output.write(data.data(), static_cast<std::streamsize>(data.size()));
    }

    void TearDown() override {
        std::filesystem::remove(m_path);
    }

    WeightReadQueue::Options options() const {
        WeightReadQueue::Options options;
        options.mode = GetParam();
        options.max_inflight = 4;
        options.max_request_bytes = request_bytes;
        options.urgent_reserved = 2;
        return options;
    }

    std::unique_ptr<WeightReadQueue> open() {
        try {
            return std::make_unique<WeightReadQueue>(m_path, options());
        } catch (const std::runtime_error&) {
            if (GetParam() == WeightFileReader::Mode::DIRECT) {
                return nullptr;
            }
            throw;
        }
    }
};

TEST_P(WeightReadQueueTest, ConcurrentSubmissionsReadExactRanges) {
    auto queue = open();
    if (!queue) {
        GTEST_SKIP() << "O_DIRECT is not supported for " << m_path;
    }
    const std::vector<Range> ranges = {{0, 4096},
                                       {100, 2 * 1024 * 1024 + 5},
                                       {request_bytes - 1, 2},
                                       {12345, 777777},
                                       {file_bytes - 123, 123},
                                       {7, 0}};
    std::vector<std::vector<char>> outputs;
    std::vector<WeightReadQueue::Handle> handles;
    for (size_t i = 0; i < ranges.size(); ++i) {
        outputs.emplace_back(ranges[i].bytes + 1, '\x5a');
        const auto priority = i % 2 ? WeightReadQueue::Priority::URGENT : WeightReadQueue::Priority::NORMAL;
        handles.push_back(queue->submit(outputs.back().data(), ranges[i].bytes, ranges[i].offset, priority));
    }
    for (size_t i = 0; i < ranges.size(); ++i) {
        handles[i].wait();
        EXPECT_TRUE(handles[i].ready());
        for (size_t byte = 0; byte < ranges[i].bytes; ++byte) {
            ASSERT_EQ(outputs[i][byte], pattern(ranges[i].offset + byte)) << "range " << i << " byte " << byte;
        }
        EXPECT_EQ(outputs[i][ranges[i].bytes], '\x5a') << "read past the requested size";
    }
}

TEST_P(WeightReadQueueTest, RejectsRangesOutsideFile) {
    auto queue = open();
    if (!queue) {
        GTEST_SKIP() << "O_DIRECT is not supported for " << m_path;
    }
    char byte = 0;
    EXPECT_THROW(queue->submit(&byte, 2, file_bytes - 1), std::out_of_range);
    EXPECT_THROW(queue->submit(&byte, 1, file_bytes + 1), std::out_of_range);
    EXPECT_THROW(queue->submit_in_place(&byte, 2, file_bytes - 1), std::out_of_range);
}

TEST_P(WeightReadQueueTest, ReadsInPlaceAcrossRequestPieces) {
    auto queue = open();
    if (!queue) {
        GTEST_SKIP() << "O_DIRECT is not supported for " << m_path;
    }
    constexpr size_t alignment = WeightFileReader::direct_alignment;
    // Unaligned ranges that span several request pieces, as MoE expert slices and KV slots do
    const std::vector<Range> ranges = {{1640, 512 * 1024},
                                       {request_bytes - 64, 3 * request_bytes},
                                       {12345, 777777},
                                       {file_bytes - 123, 123}};
    std::vector<std::vector<char>> storage;
    std::vector<char*> buffers;
    std::vector<WeightReadQueue::InPlace> reads;
    for (const auto& range : ranges) {
        storage.emplace_back(queue->in_place_capacity(range.offset, range.bytes) + alignment);
        const auto address = reinterpret_cast<uintptr_t>(storage.back().data());
        buffers.push_back(storage.back().data() + (alignment - address % alignment) % alignment);
        reads.push_back(queue->submit_in_place(buffers.back(), range.bytes, range.offset));
    }
    for (size_t i = 0; i < ranges.size(); ++i) {
        reads[i].handle.wait();
        for (size_t byte = 0; byte < ranges[i].bytes; ++byte) {
            ASSERT_EQ(buffers[i][reads[i].prefix + byte], pattern(ranges[i].offset + byte))
                << "range " << i << " byte " << byte;
        }
    }
}

TEST_P(WeightReadQueueTest, SubmittersShareOneQueue) {
    auto queue = open();
    if (!queue) {
        GTEST_SKIP() << "O_DIRECT is not supported for " << m_path;
    }
    std::vector<std::thread> threads;
    std::vector<std::string> failures(6);
    for (size_t worker = 0; worker < failures.size(); ++worker) {
        threads.emplace_back([&, worker] {
            try {
                for (size_t step = 0; step < 16; ++step) {
                    const size_t offset = (worker * 7919 + step * 32771) % (file_bytes - 1500000);
                    const size_t bytes = 1 + (worker * 104729 + step * 4099) % 1400000;
                    std::vector<char> data(bytes);
                    queue->submit(data.data(), bytes, offset).wait();
                    for (size_t i = 0; i < bytes; ++i) {
                        if (data[i] != pattern(offset + i)) {
                            failures[worker] = "mismatch at " + std::to_string(offset + i);
                            return;
                        }
                    }
                }
            } catch (const std::exception& error) {
                failures[worker] = error.what();
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (const auto& failure : failures) {
        EXPECT_TRUE(failure.empty()) << failure;
    }
}

TEST_P(WeightReadQueueTest, DestructionFinishesQueuedReads) {
    std::vector<char> data(file_bytes);
    {
        auto queue = open();
        if (!queue) {
            GTEST_SKIP() << "O_DIRECT is not supported for " << m_path;
        }
        queue->submit(data.data(), data.size(), 0);
    }
    for (size_t i = 0; i < data.size(); ++i) {
        ASSERT_EQ(data[i], pattern(i)) << "byte " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(WeightReadQueue,
                         WeightReadQueueTest,
                         ::testing::Values(WeightFileReader::Mode::BUFFERED, WeightFileReader::Mode::DIRECT),
                         [](const ::testing::TestParamInfo<WeightFileReader::Mode>& info) {
                             return info.param == WeightFileReader::Mode::DIRECT ? "direct" : "buffered";
                         });

TEST(WeightReadQueue, SharedQueueIsReusedPerFileAndMode) {
    const std::filesystem::path path = ov::test::utils::generateTestFilePrefix() + "_weight_queue_shared.bin";
    std::ofstream(path, std::ios::binary) << "weights";
    {
        WeightReadQueue::Options options;
        auto first = WeightReadQueue::shared(path, options);
        auto second = WeightReadQueue::shared(path, options);
        EXPECT_EQ(first, second);
    }
    std::filesystem::remove(path);
}

TEST(WeightReadQueue, RejectsZeroLimits) {
    WeightReadQueue::Options options;
    options.max_inflight = 0;
    EXPECT_THROW(WeightReadQueue("unused_weight_queue.bin", options), std::invalid_argument);
}

TEST(WeightReadQueue, RejectsReservationWithoutNormalCapacity) {
    WeightReadQueue::Options options;
    options.max_inflight = 2;
    options.urgent_reserved = 2;
    EXPECT_THROW(WeightReadQueue("unused_weight_queue.bin", options), std::invalid_argument);
}

// One I/O thread behind a long backlog, so requests submitted after it are still queued when cancelled or moved
class WeightReadQueueControlTest : public ::testing::Test {
protected:
    static constexpr size_t backlog_requests = 64;

    std::filesystem::path m_path;
    std::unique_ptr<WeightReadQueue> m_queue;
    std::vector<std::vector<char>> m_backlog_data;
    std::vector<WeightReadQueue::Handle> m_backlog;

    void SetUp() override {
        m_path = ov::test::utils::generateTestFilePrefix() + "_weight_queue_control.bin";
        std::vector<char> data(file_bytes);
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = pattern(i);
        }
        std::ofstream(m_path, std::ios::binary | std::ios::trunc)
            .write(data.data(), static_cast<std::streamsize>(data.size()));
        WeightReadQueue::Options options;
        options.max_inflight = 1;
        options.max_request_bytes = request_bytes;
        m_queue = std::make_unique<WeightReadQueue>(m_path, options);
        m_backlog_data.assign(backlog_requests, std::vector<char>(file_bytes));
        for (auto& out : m_backlog_data) {
            m_backlog.push_back(m_queue->submit(out.data(), out.size(), 0));
        }
    }

    void TearDown() override {
        m_queue.reset();
        std::filesystem::remove(m_path);
    }

    static void expect_read(const std::vector<char>& out, size_t offset) {
        for (size_t i = 0; i < out.size(); ++i) {
            ASSERT_EQ(out[i], pattern(offset + i)) << "byte " << i;
        }
    }

    size_t backlog_done() const {
        return static_cast<size_t>(std::count_if(m_backlog.begin(), m_backlog.end(), [](const auto& handle) {
            return handle.ready();
        }));
    }

    void finish_backlog() {
        for (size_t i = 0; i < m_backlog.size(); ++i) {
            m_backlog[i].wait();
            expect_read(m_backlog_data[i], 0);
        }
    }
};

TEST_F(WeightReadQueueControlTest, CancelDropsQueuedRead) {
    std::vector<char> out(file_bytes, '\x5a');
    auto handle = m_queue->submit(out.data(), out.size(), 0);
    EXPECT_TRUE(handle.cancel());
    EXPECT_THROW(handle.wait(), ov::util::WeightReadCanceled);
    EXPECT_TRUE(handle.ready());
    EXPECT_FALSE(handle.cancel()) << "nothing is left to drop";
    finish_backlog();
}

TEST_F(WeightReadQueueControlTest, CancelAfterCompletionHasNoEffect) {
    finish_backlog();
    std::vector<char> out(4096);
    auto handle = m_queue->submit(out.data(), out.size(), 100);
    handle.wait();
    EXPECT_FALSE(handle.cancel());
    EXPECT_NO_THROW(handle.wait());
    expect_read(out, 100);
    EXPECT_FALSE(WeightReadQueue::Handle().cancel());
    EXPECT_FALSE(WeightReadQueue::Handle().reprioritize(WeightReadQueue::Priority::URGENT));
}

TEST_F(WeightReadQueueControlTest, ReprioritizedReadOvertakesBacklog) {
    std::vector<char> out(file_bytes);
    auto handle = m_queue->submit(out.data(), out.size(), 0);
    EXPECT_TRUE(handle.reprioritize(WeightReadQueue::Priority::URGENT));
    // Polls instead of wait(), which would read the request on this thread whatever its priority
    while (!handle.ready()) {
        std::this_thread::yield();
    }
    EXPECT_LT(backlog_done(), backlog_requests);
    handle.wait();
    expect_read(out, 0);
    finish_backlog();
}

TEST_F(WeightReadQueueControlTest, GroupsAreCancelledAndReprioritizedTogether) {
    constexpr uint64_t dropped_group = 7;
    constexpr uint64_t promoted_group = 8;
    constexpr size_t per_group = 4;
    std::vector<std::vector<char>> outs(2 * per_group, std::vector<char>(request_bytes));
    std::vector<WeightReadQueue::Handle> dropped;
    std::vector<WeightReadQueue::Handle> promoted;
    for (size_t i = 0; i < per_group; ++i) {
        dropped.push_back(m_queue->submit(outs[i].data(),
                                          request_bytes,
                                          i * request_bytes,
                                          WeightReadQueue::Priority::NORMAL,
                                          dropped_group));
        promoted.push_back(m_queue->submit(outs[per_group + i].data(),
                                           request_bytes,
                                           i * request_bytes,
                                           WeightReadQueue::Priority::NORMAL,
                                           promoted_group));
    }
    EXPECT_EQ(m_queue->cancel_group(WeightReadQueue::no_group), 0u);
    EXPECT_EQ(m_queue->cancel_group(dropped_group), per_group);
    EXPECT_EQ(m_queue->reprioritize_group(promoted_group, WeightReadQueue::Priority::URGENT), per_group);
    for (const auto& handle : dropped) {
        EXPECT_THROW(handle.wait(), ov::util::WeightReadCanceled);
    }
    for (size_t i = 0; i < per_group; ++i) {
        promoted[i].wait();
        expect_read(outs[per_group + i], i * request_bytes);
    }
    finish_backlog();
}

}  // namespace ov::test

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/util/weight_file_reader.hpp"

#include <gtest/gtest.h>

#include <cstring>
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

namespace {

constexpr size_t file_bytes = 1024 * 1024 + 123;

char pattern(size_t index) {
    return static_cast<char>(index % 251u);
}

struct Range {
    size_t offset;
    size_t bytes;
};

const std::vector<Range> ranges = {
    {0, 4096},
    {100, 524288},
    {4095, 2},
    {12345, 77777},
    {file_bytes - 123, 123},
    {file_bytes - 5000, 5000},
    {7, 0},
};

}  // namespace

class WeightFileReaderTest : public ::testing::TestWithParam<WeightFileReader::Mode> {
protected:
    std::filesystem::path m_path;

    void SetUp() override {
        m_path = ov::test::utils::generateTestFilePrefix() + "_weight_reader.bin";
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

    std::unique_ptr<WeightFileReader> open() {
        try {
            return std::make_unique<WeightFileReader>(m_path, GetParam());
        } catch (const std::runtime_error& error) {
            if (GetParam() == WeightFileReader::Mode::DIRECT) {
                return nullptr;
            }
            throw;
        }
    }

    static void expect_range(const WeightFileReader& reader, Range range) {
        std::vector<char> data(range.bytes + 1, '\x5a');
        reader.read(data.data(), range.bytes, range.offset);
        for (size_t i = 0; i < range.bytes; ++i) {
            ASSERT_EQ(data[i], pattern(range.offset + i)) << "offset " << range.offset << " byte " << i;
        }
        EXPECT_EQ(data[range.bytes], '\x5a') << "read past the requested size";
    }
};

TEST_P(WeightFileReaderTest, ReadsUnalignedRanges) {
    const auto reader = open();
    if (!reader) {
        GTEST_SKIP() << "O_DIRECT is not supported for " << m_path;
    }
    EXPECT_EQ(reader->size(), file_bytes);
    EXPECT_EQ(reader->mode(), GetParam());
    for (const auto& range : ranges) {
        expect_range(*reader, range);
    }
}

TEST_P(WeightFileReaderTest, RejectsRangesOutsideFile) {
    const auto reader = open();
    if (!reader) {
        GTEST_SKIP() << "O_DIRECT is not supported for " << m_path;
    }
    char byte = 0;
    EXPECT_THROW(reader->read(&byte, 1, file_bytes), std::out_of_range);
    EXPECT_THROW(reader->read(&byte, 2, file_bytes - 1), std::out_of_range);
    EXPECT_THROW(reader->read(&byte, 1, file_bytes + 1), std::out_of_range);
    EXPECT_THROW(reader->read_in_place(&byte, 1, file_bytes), std::out_of_range);
}

TEST_P(WeightFileReaderTest, ReadsInPlace) {
    const auto reader = open();
    if (!reader) {
        GTEST_SKIP() << "O_DIRECT is not supported for " << m_path;
    }
    constexpr size_t alignment = WeightFileReader::direct_alignment;
    for (const auto& range : ranges) {
        const size_t capacity = reader->in_place_capacity(range.offset, range.bytes);
        ASSERT_GE(capacity, range.bytes);
        // Aligned, and one byte off alignment, which has to fall back to a plain read
        std::vector<char> storage(capacity + 2 * alignment);
        const auto address = reinterpret_cast<uintptr_t>(storage.data());
        char* aligned = storage.data() + (alignment - address % alignment) % alignment;
        for (char* buffer : {aligned, aligned + 1}) {
            const size_t prefix = reader->read_in_place(buffer, range.bytes, range.offset);
            ASSERT_LE(prefix + range.bytes, capacity);
            if (buffer != aligned || GetParam() == WeightFileReader::Mode::BUFFERED) {
                EXPECT_EQ(prefix, 0u);
            }
            for (size_t i = 0; i < range.bytes; ++i) {
                ASSERT_EQ(buffer[prefix + i], pattern(range.offset + i))
                    << "offset " << range.offset << " byte " << i << (buffer == aligned ? " aligned" : " unaligned");
            }
        }
    }
}

TEST_P(WeightFileReaderTest, ReadsAlignedRangesIntoAlignedMemory) {
    const auto reader = open();
    if (!reader) {
        GTEST_SKIP() << "O_DIRECT is not supported for " << m_path;
    }
    constexpr size_t alignment = WeightFileReader::direct_alignment;
    std::vector<char> storage(64 * alignment + alignment);
    const auto address = reinterpret_cast<uintptr_t>(storage.data());
    char* buffer = storage.data() + (alignment - address % alignment) % alignment;
    for (const Range range :
         {Range{0, alignment}, Range{alignment, 16 * alignment}, Range{32 * alignment, 64 * alignment}}) {
        reader->read(buffer, range.bytes, range.offset);
        for (size_t i = 0; i < range.bytes; ++i) {
            ASSERT_EQ(buffer[i], pattern(range.offset + i)) << "offset " << range.offset << " byte " << i;
        }
    }
}

TEST_P(WeightFileReaderTest, SharedReaderAcrossThreads) {
    const auto reader = open();
    if (!reader) {
        GTEST_SKIP() << "O_DIRECT is not supported for " << m_path;
    }
    std::vector<std::thread> threads;
    std::vector<std::string> failures(4);
    for (size_t worker = 0; worker < failures.size(); ++worker) {
        threads.emplace_back([&, worker] {
            try {
                for (size_t step = 0; step < 32; ++step) {
                    const size_t offset = (worker * 7919 + step * 32771) % (file_bytes - 600000);
                    const size_t bytes = 1 + (worker * 104729 + step * 4099) % 524288;
                    std::vector<char> data(bytes);
                    reader->read(data.data(), bytes, offset);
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

INSTANTIATE_TEST_SUITE_P(WeightFileReader,
                         WeightFileReaderTest,
                         ::testing::Values(WeightFileReader::Mode::BUFFERED, WeightFileReader::Mode::DIRECT),
                         [](const ::testing::TestParamInfo<WeightFileReader::Mode>& info) {
                             return info.param == WeightFileReader::Mode::DIRECT ? "direct" : "buffered";
                         });

TEST(WeightFileReader, MissingFileThrows) {
    EXPECT_THROW(WeightFileReader("does_not_exist_weight_reader.bin", WeightFileReader::Mode::BUFFERED),
                 std::runtime_error);
}

}  // namespace ov::test

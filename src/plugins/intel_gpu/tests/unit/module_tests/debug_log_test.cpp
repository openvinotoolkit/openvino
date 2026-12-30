// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "intel_gpu/runtime/debug_configuration.hpp"

namespace {
constexpr int threads = 8;
constexpr int lines = 250;

bool logs_to_file() {
#ifdef GPU_DEBUG_CONFIG
    return !ov::intel_gpu::ExecutionConfig::get_log_to_file().empty();
#else
    return false;
#endif
}

// Lets every thread write all its lines at the same time and counts the captured lines that match `whole`.
int count_whole_lines(void (*write_line)(int thread, int line), const std::regex& whole) {
    testing::internal::CaptureStdout();
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        workers.emplace_back([t, write_line] {
            for (int i = 0; i < lines; ++i) {
                write_line(t, i);
            }
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    std::istringstream out(testing::internal::GetCapturedStdout());
    const std::regex color("\x1b\\[[0-9;]*m");
    int count = 0;
    for (std::string line; std::getline(out, line);) {
        count += std::regex_match(std::regex_replace(line, color, ""), whole) ? 1 : 0;
    }
    return count;
}
}  // namespace

// The streams of a model, and the ranks of a model-parallel one, log from several threads at once.
TEST(debug_log_test, lines_of_concurrent_threads_are_written_whole) {
#ifdef GPU_DEBUG_CONFIG
    if (logs_to_file()) {
        GTEST_SKIP() << "the log goes to a file";
    }
    const auto write_line = [](int t, int i) {
        GPU_DEBUG_THREAD_SAFE_COUT << "thread " << t << " line " << i << " end" << std::endl;
    };
    EXPECT_EQ(count_whole_lines(write_line, std::regex(R"(GPU_Debug: \S+: thread \d+ line \d+ end)")), threads * lines);
#else
    GTEST_SKIP() << "GPU_DEBUG_THREAD_SAFE_* write nothing without the GPU debug caps";
#endif
}

TEST(debug_log_test, a_line_written_by_several_statements_stays_whole) {
    if (logs_to_file()) {
        GTEST_SKIP() << "the log goes to a file";
    }
    const auto write_line = [](int t, int i) {
        auto& log = ov::intel_gpu::get_thread_safe_verbose_stream();
        log << "thread " << t;
        log << " line " << i;
        log << " end" << std::endl;
    };
    EXPECT_EQ(count_whole_lines(write_line, std::regex(R"(thread \d+ line \d+ end)")), threads * lines);
}

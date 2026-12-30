// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <common_test_utils/test_common.hpp>

#include "openvino/runtime/threading/istreams_executor.hpp"
#include "os/cpu_map_info.hpp"

using namespace testing;
using namespace ov;
using namespace threading;

namespace {

#if defined(__linux__) || defined(_WIN32)

struct MakeDefaultMultiThreadsTestCase {
    std::vector<std::vector<int>> _proc_type_table;
    int _num_streams;
    std::vector<std::vector<int>> _streams_info_table;
    bool _cores_limit = true;
};

class MakeDefaultMultiThreadsTest : public ov::test::TestsCommon,
                                    public testing::WithParamInterface<std::tuple<MakeDefaultMultiThreadsTestCase>> {
public:
    void SetUp() override {
        auto test_data = std::get<0>(GetParam());

        CPU& cpu = cpu_info();
        cpu._org_proc_type_table = test_data._proc_type_table;
        cpu._proc_type_table = test_data._proc_type_table;
        cpu._numa_nodes =
            test_data._proc_type_table.size() > 1 ? static_cast<int>(test_data._proc_type_table.size()) - 1 : 1;

        ov::threading::IStreamsExecutor::Config config{"make default multi threads test",
                                                       test_data._num_streams,
                                                       0,
                                                       ov::hint::SchedulingCoreType::ANY_CORE,
                                                       false,
                                                       false,
                                                       test_data._cores_limit};
        auto streamsConfig = ov::threading::IStreamsExecutor::Config::make_default_multi_threaded(config);

        ASSERT_EQ(streamsConfig.get_streams_info_table(), test_data._streams_info_table);
        if (!test_data._cores_limit) {
            ASSERT_EQ(streamsConfig.get_streams(), test_data._num_streams);
            ASSERT_EQ(streamsConfig.get_threads(), test_data._num_streams);
            ASSERT_EQ(streamsConfig.get_threads_per_stream(), 0);
        }
    }
};

MakeDefaultMultiThreadsTestCase _1sockets_streams_1 = {
    // param[in]: proc_type_table, {total processors, number of physical processors, number of Efficient processors,
    // number of hyper threading processors}
    {
        {12, 6, 0, 0, 6, 0, 0},
    },
    1,  // param[in]: the number of streams
    // param[out]: streams info table
    {
        {1, ALL_PROC, 12, 0, 0},
        {0, MAIN_CORE_PROC, 6, 0, 0},
        {0, HYPER_THREADING_PROC, 6, 0, 0},
    },
};

MakeDefaultMultiThreadsTestCase _1sockets_streams_2 = {
    {
        {12, 6, 0, 0, 6, 0, 0},
    },
    2,
    {
        {1, MAIN_CORE_PROC, 6, 0, 0},
        {1, HYPER_THREADING_PROC, 6, 0, 0},
    },
};

MakeDefaultMultiThreadsTestCase _2sockets_streams_1 = {
    {
        {72, 36, 0, 0, 36, -1, -1},
        {36, 18, 0, 0, 18, 0, 0},
        {36, 18, 0, 0, 18, 1, 1},
    },
    1,
    {
        {1, ALL_PROC, 72, -1, -1},
        {0, MAIN_CORE_PROC, 18, 0, 0},
        {0, MAIN_CORE_PROC, 18, 1, 1},
        {0, HYPER_THREADING_PROC, 18, 0, 0},
        {0, HYPER_THREADING_PROC, 18, 1, 1},
    },
};

MakeDefaultMultiThreadsTestCase _2sockets_streams_4 = {
    {
        {72, 36, 0, 0, 36, -1, -1},
        {36, 18, 0, 0, 18, 0, 0},
        {36, 18, 0, 0, 18, 1, 1},
    },
    4,
    {
        {1, MAIN_CORE_PROC, 18, 0, 0},
        {1, MAIN_CORE_PROC, 18, 1, 1},
        {1, HYPER_THREADING_PROC, 18, 0, 0},
        {1, HYPER_THREADING_PROC, 18, 1, 1},
    },
};

MakeDefaultMultiThreadsTestCase _pecore24_streams_1 = {
    {
        {24, 8, 8, 0, 8, 0, 0},
    },
    1,
    {
        {1, ALL_PROC, 24, 0, 0},
        {0, MAIN_CORE_PROC, 8, 0, 0},
        {0, EFFICIENT_CORE_PROC, 8, 0, 0},
        {0, HYPER_THREADING_PROC, 8, 0, 0},
    },
};

MakeDefaultMultiThreadsTestCase _pecore24_streams_3 = {
    {
        {24, 8, 8, 0, 8, 0, 0},
    },
    3,
    {
        {1, MAIN_CORE_PROC, 8, 0, 0},
        {1, EFFICIENT_CORE_PROC, 8, 0, 0},
        {1, HYPER_THREADING_PROC, 8, 0, 0},
    },
};

MakeDefaultMultiThreadsTestCase _pecore32_streams_1 = {
    {
        {32, 8, 16, 0, 8, 0, 0},
    },
    1,
    {
        {1, ALL_PROC, 32, 0, 0},
        {0, MAIN_CORE_PROC, 8, 0, 0},
        {0, EFFICIENT_CORE_PROC, 16, 0, 0},
        {0, HYPER_THREADING_PROC, 8, 0, 0},
    },
};

MakeDefaultMultiThreadsTestCase _pecore32_streams_5 = {
    {
        {32, 8, 16, 0, 8, 0, 0},
    },
    5,
    {
        {1, MAIN_CORE_PROC, 5, 0, 0},
        {3, EFFICIENT_CORE_PROC, 5, 0, 0},
        {1, HYPER_THREADING_PROC, 5, 0, 0},
    },
};

// Regression test for issue #39171: infinite loop when requested streams exceed available cores
// with cores_limit=false. Synthetic topology: ALL=4, MAIN=2, EFFICIENT=2, requested streams=5.
// With cores_limit=false, the requested stream count is preserved and stream allocation remains delegated.
MakeDefaultMultiThreadsTestCase _infinite_loop_regression_39171 = {
    {
        {4, 2, 2, 0, 0, 0, 0},
    },
    5,
    {},
    false,
};

MakeDefaultMultiThreadsTestCase _feasible_no_core_limit_39171 = {
    {
        {4, 2, 2, 0, 0, 0, 0},
    },
    4,
    {},
    false,
};

// Automatic P+LP sizing: 3 streams across 2 MAIN and 4 LP cores use width 2 on each row.
MakeDefaultMultiThreadsTestCase _p_lp_streams_3 = {
    {
        {6, 2, 0, 4, 0, 0, 0},
    },
    3,
    {
        {1, MAIN_CORE_PROC, 2, 0, 0},
        {2, LP_EFFICIENT_CORE_PROC, 2, 0, 0},
    },
    true,
};

// Automatic P+LP sizing reduces initial width 3 (4/3 + 5/3 = 2 < 3) down to width 2 (4/2 + 5/2 = 4 >= 3).
MakeDefaultMultiThreadsTestCase _p_lp_width_reduction_streams_3 = {
    {
        {9, 4, 0, 5, 0, 0, 0},
    },
    3,
    {
        {2, MAIN_CORE_PROC, 2, 0, 0},
        {1, LP_EFFICIENT_CORE_PROC, 2, 0, 0},
    },
    true,
};

TEST_P(MakeDefaultMultiThreadsTest, MakeDefaultMultiThreads) {}

INSTANTIATE_TEST_SUITE_P(smoke_MakeDefaultMultiThreads,
                         MakeDefaultMultiThreadsTest,
                         testing::Values(_1sockets_streams_1,
                                         _1sockets_streams_2,
                                         _2sockets_streams_1,
                                         _2sockets_streams_4,
                                         _pecore24_streams_1,
                                         _pecore24_streams_3,
                                         _pecore32_streams_1,
                                         _pecore32_streams_5,
                                         _infinite_loop_regression_39171,
                                         _feasible_no_core_limit_39171,
                                         _p_lp_streams_3,
                                         _p_lp_width_reduction_streams_3));
#endif
}  // namespace

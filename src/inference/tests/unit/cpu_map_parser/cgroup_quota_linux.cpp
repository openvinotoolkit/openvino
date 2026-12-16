// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <map>
#include <string>
#include <vector>

#include "openvino/runtime/system_conf.hpp"
#include "os/cpu_map_info.hpp"

namespace {

#ifdef __linux__

int parse_from_map(const std::map<std::string, std::string>& files) {
    return ov::parse_cgroup_cpu_quota_linux([&](const std::string& path, std::string& out) {
        auto it = files.find(path);
        if (it == files.end()) {
            return false;
        }
        out = it->second;
        return true;
    });
}

TEST(LinuxCgroupCpuQuotaTests, CgroupV2Unlimited) {
    const std::map<std::string, std::string> files = {
        {"/proc/self/cgroup", "0::/\n"},
        {"/sys/fs/cgroup/cpu.max", "max 100000\n"},
    };
    EXPECT_EQ(-1, parse_from_map(files));
}

TEST(LinuxCgroupCpuQuotaTests, CgroupV2IntegerQuota) {
    const std::map<std::string, std::string> files = {
        {"/proc/self/cgroup", "0::/\n"},
        {"/sys/fs/cgroup/cpu.max", "600000 100000\n"},
    };
    EXPECT_EQ(6, parse_from_map(files));
}

TEST(LinuxCgroupCpuQuotaTests, CgroupV2FractionalAndSubUnitQuota) {
    EXPECT_EQ(3,
              parse_from_map({
                  {"/proc/self/cgroup", "0::/\n"},
                  {"/sys/fs/cgroup/cpu.max", "250000 100000\n"},
              }));
    EXPECT_EQ(1,
              parse_from_map({
                  {"/proc/self/cgroup", "0::/\n"},
                  {"/sys/fs/cgroup/cpu.max", "50000 100000\n"},
              }));
}

TEST(LinuxCgroupCpuQuotaTests, CgroupV2HierarchicalAncestorMinimumAndSubrootStripping) {
    const std::map<std::string, std::string> files = {
        {"/proc/self/cgroup", "0::/kubepods.slice/pod123\n"},
        {"/proc/self/mountinfo", "28 20 0:25 /kubepods.slice /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw\n"},
        {"/sys/fs/cgroup/cpu.max", "800000 100000\n"},
        {"/sys/fs/cgroup/pod123/cpu.max", "1200000 100000\n"},
    };
    EXPECT_EQ(8, parse_from_map(files));

    // Partial segment prefix (/foo must not strip /foobar).
    EXPECT_EQ(4,
              parse_from_map({
                  {"/proc/self/cgroup", "0::/foobar\n"},
                  {"/proc/self/mountinfo", "28 20 0:25 /foo /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n"},
                  {"/sys/fs/cgroup/cpu.max", "max 100000\n"},
                  {"/sys/fs/cgroup/foobar/cpu.max", "400000 100000\n"},
              }));
}

TEST(LinuxCgroupCpuQuotaTests, CgroupV1QuotaWithMountinfoHierarchyAndFallback) {
    const std::map<std::string, std::string> with_mountinfo = {
        {"/proc/self/cgroup", "5:cpuset:/\n4:cpu,cpuacct:/docker/cid/leaf\n"},
        {"/proc/self/mountinfo",
         "30 22 0:26 / /sys/fs/cgroup/cpuset rw - cgroup cgroup rw,cpuset\n"
         "31 22 0:27 /docker/cid /sys/fs/cgroup/cpu,cpuacct rw - cgroup cgroup rw,cpu,cpuacct\n"},
        {"/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "800000\n"},
        {"/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000\n"},
        {"/sys/fs/cgroup/cpu,cpuacct/leaf/cpu.cfs_quota_us", "500000\n"},
        {"/sys/fs/cgroup/cpu,cpuacct/leaf/cpu.cfs_period_us", "100000\n"},
    };
    EXPECT_EQ(5, parse_from_map(with_mountinfo));

    const std::map<std::string, std::string> fallback_no_mountinfo = {
        {"/proc/self/cgroup", "4:cpu:/\n"},
        {"/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "400000\n"},
        {"/sys/fs/cgroup/cpu/cpu.cfs_period_us", "100000\n"},
    };
    EXPECT_EQ(4, parse_from_map(fallback_no_mountinfo));
}

TEST(LinuxCgroupCpuQuotaTests, HybridV1AndV2UsesStricterQuota) {
    const std::map<std::string, std::string> files = {
        {"/proc/self/cgroup", "4:cpu:/\n0::/\n"},
        {"/sys/fs/cgroup/cpu.max", "1000000 100000\n"},
        {"/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "400000\n"},
        {"/sys/fs/cgroup/cpu/cpu.cfs_period_us", "100000\n"},
    };
    EXPECT_EQ(4, parse_from_map(files));
}

TEST(LinuxCgroupCpuQuotaTests, CgroupV1UnlimitedOverflowAndMalformedIgnored) {
    EXPECT_EQ(-1,
              parse_from_map({
                  {"/proc/self/cgroup", "4:cpu:/\n"},
                  {"/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "-1\n"},
                  {"/sys/fs/cgroup/cpu/cpu.cfs_period_us", "100000\n"},
              }));
    EXPECT_EQ(-1,
              parse_from_map({
                  {"/proc/self/cgroup", "5:cpuset:/\n"},
                  {"/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "200000\n"},
                  {"/sys/fs/cgroup/cpu/cpu.cfs_period_us", "100000\n"},
              }));
    EXPECT_EQ(-1,
              parse_from_map({
                  {"/proc/self/cgroup", "0::/\n"},
                  {"/sys/fs/cgroup/cpu.max", "garbage 0\n"},
              }));
    EXPECT_EQ(-1,
              parse_from_map({
                  {"/proc/self/cgroup", "0::/\n"},
                  {"/sys/fs/cgroup/cpu.max", "300000000000000 100000\n"},
              }));
    EXPECT_EQ(1000000000,
              parse_from_map({
                  {"/proc/self/cgroup", "0::/\n"},
                  {"/sys/fs/cgroup/cpu.max", "100000000000000 100000\n"},
              }));
}

TEST(LinuxCgroupCpuQuotaTests, ApplyQuotaPrioritizesAllTiersAndRetainsPhysicalCoreCount) {
    // 2 P-cores (1,3) + 2 HT siblings (0,2) + 2 E-cores (4,5) + 2 LP E-cores (6,7)
    std::vector<std::vector<int>> cpu_map = {
        {0, 0, 0, 0, ov::HYPER_THREADING_PROC, 0, ov::NOT_USED},
        {1, 0, 0, 0, ov::MAIN_CORE_PROC, 0, ov::NOT_USED},
        {2, 0, 0, 1, ov::HYPER_THREADING_PROC, 1, ov::NOT_USED},
        {3, 0, 0, 1, ov::MAIN_CORE_PROC, 1, ov::NOT_USED},
        {4, 0, 0, 2, ov::EFFICIENT_CORE_PROC, 2, ov::NOT_USED},
        {5, 0, 0, 3, ov::EFFICIENT_CORE_PROC, 2, ov::NOT_USED},
        {6, 0, 0, 4, ov::LP_EFFICIENT_CORE_PROC, 3, ov::NOT_USED},
        {7, 0, 0, 5, ov::LP_EFFICIENT_CORE_PROC, 3, ov::NOT_USED},
    };
    std::vector<std::vector<int>> proc_table = {{8, 2, 2, 2, 2, 0, 0}};
    std::map<int, int> numa_map;
    std::map<int, int> socket_map;
    int processors = 8;
    int sockets = 1;
    int numa_nodes = 1;
    int cores = 6;

    // Quota = 7: keeps 2 P-cores + 2 E-cores + 2 LP E-cores + 1 HT sibling.
    ov::apply_cgroup_cpu_quota_linux(7,
                                     processors,
                                     sockets,
                                     numa_nodes,
                                     cores,
                                     numa_map,
                                     socket_map,
                                     proc_table,
                                     cpu_map);

    EXPECT_EQ(7, processors);
    EXPECT_EQ(6, cores);
    EXPECT_EQ(1, sockets);
    EXPECT_EQ(1, numa_nodes);
    ASSERT_EQ(1U, proc_table.size());
    EXPECT_EQ((std::vector<int>{7, 2, 2, 2, 1, 0, 0}), proc_table[0]);
    ASSERT_EQ(7U, cpu_map.size());
    EXPECT_EQ(0, cpu_map[0][ov::CPU_MAP_PROCESSOR_ID]);
    EXPECT_EQ(ov::HYPER_THREADING_PROC, cpu_map[0][ov::CPU_MAP_CORE_TYPE]);
}

TEST(LinuxCgroupCpuQuotaTests, ApplyQuotaPreservesSingleSocketMultiNumaAndComposesPriorMaps) {
    // 1 socket (remapped from hardware socket 1), 2 NUMA nodes (remapped from hardware nodes 2, 3)
    std::vector<std::vector<int>> cpu_map = {
        {10, 0, 0, 0, ov::MAIN_CORE_PROC, 0, ov::NOT_USED},
        {11, 0, 0, 1, ov::MAIN_CORE_PROC, 1, ov::NOT_USED},
        {12, 1, 0, 2, ov::MAIN_CORE_PROC, 2, ov::NOT_USED},
        {13, 1, 0, 3, ov::MAIN_CORE_PROC, 3, ov::NOT_USED},
        {14, 0, 0, 0, ov::HYPER_THREADING_PROC, 0, ov::NOT_USED},
        {15, 1, 0, 2, ov::HYPER_THREADING_PROC, 2, ov::NOT_USED},
    };
    std::vector<std::vector<int>> proc_table = {
        {6, 4, 0, 0, 2, -1, 0},
        {3, 2, 0, 0, 1, 0, 0},
        {3, 2, 0, 0, 1, 1, 0},
    };
    std::map<int, int> numa_map = {{0, 2}, {1, 3}};
    std::map<int, int> socket_map = {{0, 1}};
    int processors = 6;
    int sockets = 1;
    int numa_nodes = 2;
    int cores = 4;

    ov::apply_cgroup_cpu_quota_linux(4,
                                     processors,
                                     sockets,
                                     numa_nodes,
                                     cores,
                                     numa_map,
                                     socket_map,
                                     proc_table,
                                     cpu_map);

    EXPECT_EQ(4, processors);
    EXPECT_EQ(4, cores);
    EXPECT_EQ(1, sockets);
    EXPECT_EQ(2, numa_nodes);
    EXPECT_EQ((std::map<int, int>{{0, 2}, {1, 3}}), numa_map);
    EXPECT_EQ((std::map<int, int>{{0, 1}}), socket_map);
    ASSERT_EQ(3U, proc_table.size());
    EXPECT_EQ((std::vector<int>{4, 4, 0, 0, 0, -1, 0}), proc_table[0]);
    EXPECT_EQ((std::vector<int>{2, 2, 0, 0, 0, 0, 0}), proc_table[1]);
    EXPECT_EQ((std::vector<int>{2, 2, 0, 0, 0, 1, 0}), proc_table[2]);
}

TEST(LinuxCgroupCpuQuotaTests, ApplyQuotaHandlesMultiSocketNonZeroSocketOnlyAndOrphanHtPromotion) {
    // Socket 0 has only E-cores; socket 2 (non-zero!) has P-cores + HT siblings.
    std::vector<std::vector<int>> cpu_map = {
        {0, 0, 0, 0, ov::EFFICIENT_CORE_PROC, 0, ov::NOT_USED},
        {1, 0, 0, 1, ov::EFFICIENT_CORE_PROC, 0, ov::NOT_USED},
        {2, 2, 2, 2, ov::MAIN_CORE_PROC, 2, ov::NOT_USED},
        {3, 2, 2, 3, ov::MAIN_CORE_PROC, 3, ov::NOT_USED},
    };
    std::vector<std::vector<int>> proc_table = {
        {4, 2, 2, 0, 0, -1, -1},
        {2, 0, 2, 0, 0, 0, 0},
        {2, 2, 0, 0, 0, 2, 2},
    };
    std::map<int, int> numa_map;
    std::map<int, int> socket_map;
    int processors = 4;
    int sockets = 2;
    int numa_nodes = 2;
    int cores = 4;

    ov::apply_cgroup_cpu_quota_linux(2,
                                     processors,
                                     sockets,
                                     numa_nodes,
                                     cores,
                                     numa_map,
                                     socket_map,
                                     proc_table,
                                     cpu_map);

    EXPECT_EQ(2, processors);
    EXPECT_EQ(2, cores);
    EXPECT_EQ(1, sockets);
    EXPECT_EQ(1, numa_nodes);
    EXPECT_EQ((std::map<int, int>{{0, 2}}), numa_map);
    EXPECT_EQ((std::map<int, int>{{0, 2}}), socket_map);
    ASSERT_EQ(1U, proc_table.size());
    EXPECT_EQ((std::vector<int>{2, 2, 0, 0, 0, 0, 0}), proc_table[0]);
    EXPECT_EQ(0, cpu_map[0][ov::CPU_MAP_SOCKET_ID]);
    EXPECT_EQ(0, cpu_map[0][ov::CPU_MAP_NUMA_NODE_ID]);
}

TEST(LinuxCgroupCpuQuotaTests, ApplyQuotaNoOpForLargeQuotaAndBlockedRows) {
    std::vector<std::vector<int>> cpu_map = {
        {0, 0, 0, 0, ov::MAIN_CORE_PROC, 0, ov::NOT_USED},
        {1, 0, 0, 1, ov::MAIN_CORE_PROC, 1, ov::NOT_USED},
        {2, 0, 0, 2, ov::LP_EFFICIENT_CORE_PROC, 2, ov::CPU_BLOCKED},
        {3, 0, 0, 3, ov::LP_EFFICIENT_CORE_PROC, 2, ov::CPU_BLOCKED},
    };
    std::vector<std::vector<int>> proc_table = {{2, 2, 0, 0, 0, 0, 0}};
    std::map<int, int> numa_map;
    std::map<int, int> socket_map;
    int processors = 2;
    int sockets = 1;
    int numa_nodes = 1;
    int cores = 2;

    // Quota equals available non-blocked processors (2): must be a no-op.
    ov::apply_cgroup_cpu_quota_linux(2,
                                     processors,
                                     sockets,
                                     numa_nodes,
                                     cores,
                                     numa_map,
                                     socket_map,
                                     proc_table,
                                     cpu_map);
    EXPECT_EQ(2, processors);
    EXPECT_EQ(4U, cpu_map.size());

    // Large quota must be an immediate no-op without allocating.
    ov::apply_cgroup_cpu_quota_linux(1000000000,
                                     processors,
                                     sockets,
                                     numa_nodes,
                                     cores,
                                     numa_map,
                                     socket_map,
                                     proc_table,
                                     cpu_map);
    EXPECT_EQ(2, processors);
    EXPECT_EQ(4U, cpu_map.size());

    // Quota = 1: skips blocked rows and keeps only processor 0.
    ov::apply_cgroup_cpu_quota_linux(1,
                                     processors,
                                     sockets,
                                     numa_nodes,
                                     cores,
                                     numa_map,
                                     socket_map,
                                     proc_table,
                                     cpu_map);
    EXPECT_EQ(1, processors);
    ASSERT_EQ(1U, cpu_map.size());
    EXPECT_EQ(0, cpu_map[0][ov::CPU_MAP_PROCESSOR_ID]);
}

TEST(LinuxCgroupCpuQuotaTests, ApplyQuotaPromotesOrphanedHyperThreadingRow) {
    // Core 0 only has an HT sibling (0); core 1 has both HT (2) and MAIN (3).
    // With quota = 2, tier selection keeps MAIN (3) then HT (0), leaving HT (0) orphaned -> promoted to MAIN.
    std::vector<std::vector<int>> cpu_map = {
        {0, 0, 0, 0, ov::HYPER_THREADING_PROC, 0, ov::NOT_USED},
        {2, 0, 0, 1, ov::HYPER_THREADING_PROC, 1, ov::NOT_USED},
        {3, 0, 0, 1, ov::MAIN_CORE_PROC, 1, ov::NOT_USED},
    };
    std::vector<std::vector<int>> proc_table = {{3, 1, 0, 0, 2, 0, 0}};
    std::map<int, int> numa_map;
    std::map<int, int> socket_map;
    int processors = 3;
    int sockets = 1;
    int numa_nodes = 1;
    int cores = 2;

    ov::apply_cgroup_cpu_quota_linux(2,
                                     processors,
                                     sockets,
                                     numa_nodes,
                                     cores,
                                     numa_map,
                                     socket_map,
                                     proc_table,
                                     cpu_map);

    EXPECT_EQ(2, processors);
    EXPECT_EQ(2, cores);
    EXPECT_EQ((std::vector<int>{2, 2, 0, 0, 0, 0, 0}), proc_table[0]);
    EXPECT_EQ(ov::MAIN_CORE_PROC, cpu_map[0][ov::CPU_MAP_CORE_TYPE]);
    EXPECT_EQ(ov::MAIN_CORE_PROC, cpu_map[1][ov::CPU_MAP_CORE_TYPE]);
}

#endif

}  // namespace

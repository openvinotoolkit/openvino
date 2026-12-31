// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "cgroup_cpu_quota.hpp"

#include <gtest/gtest.h>

#include <map>
#include <string>

namespace {

int parse_from_map(const std::map<std::string, std::string>& files) {
    return ov::intel_cpu::parse_cgroup_cpu_quota_linux([&](const std::string& path, std::string& out) {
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
    std::map<std::string, std::string> files = {
        {"/proc/self/cgroup", "0::/\n"},
        {"/sys/fs/cgroup/cpu.max", "600000 100000\n"},
    };
    EXPECT_EQ(6, parse_from_map(files));
    files["/proc/self/mountinfo"] = "";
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

    // /foo is not an ancestor of /foobar, even at the conventional mount point.
    std::map<std::string, std::string> unrelated = {
        {"/proc/self/cgroup", "0::/foobar\n"},
        {"/proc/self/mountinfo", "28 20 0:25 /foo /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n"},
        {"/sys/fs/cgroup/cpu.max", "100000 100000\n"},
        {"/sys/fs/cgroup/foobar/cpu.max", "400000 100000\n"},
    };
    EXPECT_EQ(-1, parse_from_map(unrelated));
    unrelated["/proc/self/mountinfo"] += "29 20 0:25 /foobar /leaf rw - cgroup2 cgroup2 rw\n";
    unrelated["/leaf/cpu.max"] = "300000 100000\n";
    EXPECT_EQ(3, parse_from_map(unrelated));
}

TEST(LinuxCgroupCpuQuotaTests, CgroupV2ChecksAllVisibleAncestorsRegardlessOfMountOrder) {
    const std::string leaf = "28 20 0:25 /pod/task /leaf rw - cgroup2 cgroup2 rw\n";
    const std::string hierarchy = "29 20 0:25 / /full rw - cgroup2 cgroup2 rw\n";
    std::map<std::string, std::string> files = {
        {"/proc/self/cgroup", "0::/pod/task\n"},
        {"/proc/self/mountinfo", leaf + hierarchy},
        {"/leaf/cpu.max", "300000 100000\n"},
        {"/full/pod/cpu.max", "200000 100000\n"},
        {"/full/pod/task/cpu.max", "300000 100000\n"},
    };
    EXPECT_EQ(2, parse_from_map(files));
    files["/proc/self/mountinfo"] = hierarchy + leaf;
    EXPECT_EQ(2, parse_from_map(files));
}

TEST(LinuxCgroupCpuQuotaTests, CgroupV1ChecksOnlyMountsCoveringTheProcess) {
    const std::map<std::string, std::string> files = {
        {"/proc/self/cgroup", "4:cpu,cpuacct:/pod/task\n"},
        {"/proc/self/mountinfo",
         "28 20 0:25 /pod/task /leaf rw - cgroup cgroup rw,cpu,cpuacct\n"
         "29 20 0:25 /other /other rw - cgroup cgroup rw,cpu,cpuacct\n"
         "30 20 0:25 /pod /parent rw - cgroup cgroup rw,cpu,cpuacct\n"},
        {"/leaf/cpu.cfs_quota_us", "300000\n"},
        {"/leaf/cpu.cfs_period_us", "100000\n"},
        {"/other/cpu.cfs_quota_us", "100000\n"},
        {"/other/cpu.cfs_period_us", "100000\n"},
        {"/parent/cpu.cfs_quota_us", "200000\n"},
        {"/parent/cpu.cfs_period_us", "100000\n"},
    };
    EXPECT_EQ(2, parse_from_map(files));
}

TEST(LinuxCgroupCpuQuotaTests, NestedMountHidesOnlyTheCoveredSubtree) {
    const std::map<std::string, std::string> files = {
        {"/proc/self/cgroup", "0::/team/pod/task\n"},
        {"/proc/self/mountinfo",
         "28 20 0:25 / /full rw - cgroup2 cgroup2 rw\n"
         "29 28 0:25 /other /full/team/pod rw - cgroup2 cgroup2 rw\n"},
        {"/full/team/cpu.max", "200000 100000\n"},
        {"/full/team/pod/cpu.max", "100000 100000\n"},
    };
    EXPECT_EQ(2, parse_from_map(files));
}

TEST(LinuxCgroupCpuQuotaTests, StackedMountHidesAnOtherwiseMatchingRoot) {
    const std::string parent = "28 20 0:25 /pod /cg rw - cgroup2 cgroup2 rw\n";
    const std::string overlay = "29 28 0:25 /other /cg rw - cgroup2 cgroup2 rw\n";
    const std::string leaf = "30 20 0:25 /pod/task /leaf rw - cgroup2 cgroup2 rw\n";
    std::map<std::string, std::string> files = {
        {"/proc/self/cgroup", "0::/pod/task\n"},
        {"/proc/self/mountinfo", parent + overlay + leaf},
        {"/cg/cpu.max", "100000 100000\n"},
        {"/leaf/cpu.max", "300000 100000\n"},
    };
    EXPECT_EQ(3, parse_from_map(files));
    files["/proc/self/mountinfo"] = leaf + overlay + parent;
    EXPECT_EQ(3, parse_from_map(files));
}

TEST(LinuxCgroupCpuQuotaTests, CoveredAncestorHidesOnlyMountsOnTheLowerLayer) {
    std::map<std::string, std::string> files = {
        {"/proc/self/cgroup", "0::/pod/task\n"},
        {"/proc/self/mountinfo",
         "22 21 0:25 /pod/task /old/cg rw - cgroup2 cgroup2 rw\n"
         "23 21 0:23 / /old rw - tmpfs tmpfs rw\n"
         "21 20 0:21 / /old rw - tmpfs tmpfs rw\n"
         "24 20 0:25 /pod/task /leaf rw - cgroup2 cgroup2 rw\n"},
        {"/old/cg/cpu.max", "100000 100000\n"},
        {"/leaf/cpu.max", "300000 100000\n"},
    };
    // The file on the replacement tmpfs is unrelated to the hidden cgroup.
    EXPECT_EQ(3, parse_from_map(files));
    files["/proc/self/mountinfo"] += "25 23 0:25 /pod/task /old/cg rw - cgroup2 cgroup2 rw\n";
    EXPECT_EQ(1, parse_from_map(files));
}

TEST(LinuxCgroupCpuQuotaTests, HiddenChildDoesNotBlockVisibleHierarchy) {
    const std::map<std::string, std::string> files = {
        {"/proc/self/cgroup", "4:cpu:/pod\n"},
        {"/proc/self/mountinfo",
         "21 20 0:21 / /cg rw - tmpfs tmpfs rw\n"
         "22 21 0:22 / /cg/pod rw - tmpfs tmpfs rw\n"
         "23 21 0:25 / /cg rw - cgroup cgroup rw,cpu\n"},
        {"/cg/pod/cpu.cfs_quota_us", "200000\n"},
        {"/cg/pod/cpu.cfs_period_us", "100000\n"},
    };
    EXPECT_EQ(2, parse_from_map(files));
}

TEST(LinuxCgroupCpuQuotaTests, DecodesMountRootAndPointOnce) {
    const std::map<std::string, std::string> files = {
        {"/proc/self/cgroup", "0::/team A/task\n"},
        {"/proc/self/mountinfo", R"(28 20 0:25 /team\040A /cpu\040mount\011\012\134040 rw - cgroup2 cgroup2 rw)"},
        {"/cpu mount\t\n\\040/task/cpu.max", "200000 100000\n"},
    };
    EXPECT_EQ(2, parse_from_map(files));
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

}  // namespace

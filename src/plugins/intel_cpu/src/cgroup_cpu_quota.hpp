// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <string>

namespace ov::intel_cpu {

using CgroupFileReader = std::function<bool(const std::string&, std::string&)>;

// Round the strictest visible CPU bandwidth limit up to whole threads, or return -1 if unlimited.
int parse_cgroup_cpu_quota_linux(const CgroupFileReader& read_file);
int get_cgroup_cpu_quota();

}  // namespace ov::intel_cpu

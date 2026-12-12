// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#ifdef CPU_DEBUG_CAPS
#    include <node.h>

#    include "utils/debug_caps_config.h"

namespace ov::intel_cpu {

// Makes a name usable inside a file name: path separators, spaces and ':' are replaced.
void formatNodeName(std::string& name);

void dumpInputBlobs(const NodePtr& node, const DebugCapsConfig& config, int count = -1);
void dumpOutputBlobs(const NodePtr& node, const DebugCapsConfig& config, int count = -1);

class DumpHelper {
    const NodePtr& node;
    const int count;
    const DebugCapsConfig& config;

public:
    explicit DumpHelper(const NodePtr& _node, const DebugCapsConfig& _config, int _count = -1)
        : node(_node),
          count(_count),
          config(_config) {
        dumpInputBlobs(node, config, count);
    }

    ~DumpHelper() {
        dumpOutputBlobs(node, config, count);
    }
};

#    define DUMP(...) DumpHelper __helper##__node(__VA_ARGS__);
}  // namespace ov::intel_cpu

#else  // CPU_DEBUG_CAPS
#    define DUMP(...)
#endif  // CPU_DEBUG_CAPS

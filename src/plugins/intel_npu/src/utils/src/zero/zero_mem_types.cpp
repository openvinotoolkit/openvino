// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_mem_types.hpp"

namespace intel_npu {

const char* memory_purpose_to_string(const memory_purpose purpose) {
    switch (purpose) {
    case memory_purpose::input:
        return "input";
    case memory_purpose::output:
        return "output";
    case memory_purpose::input_output:
        return "input_output";
    case memory_purpose::unknown:
    default:
        return "unknown";
    }
}

}  // namespace intel_npu

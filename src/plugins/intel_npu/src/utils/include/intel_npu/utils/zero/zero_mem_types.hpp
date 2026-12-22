// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <string>
#include <utility>

namespace intel_npu {

/**
 * @brief The direction of a level zero memory allocation. It is only reported in the memory allocation logs.
 * @details input and output are the memory of a tensor of a network port, input_output is the memory of a tensor that
 * is bound to a port as both. The memory of a variable state is reported as input, it is never reported as output or
 * input_output, and it is not allocated with the flags of an input memory. unknown is anything else, for example the
 * memory of a tensor provided by the user, which is imported into the level zero context without knowing whether it is
 * an input or an output. Where the memory comes from is told by the allocation name.
 */
enum class memory_purpose : uint8_t { unknown = 0, input, output, input_output };

const char* memory_purpose_to_string(memory_purpose purpose);

/**
 * @brief Describes a level zero memory allocation. It is only reported in the memory allocation logs.
 * @details The name is free text; the tensors build it with make_allocation_name() (see zero_tensor.hpp). An empty name
 * is reported as it is. A default info is reported as an unknown purpose with the name "other:-". It is used only
 * when a new level zero memory is allocated or imported. When the memory is already in the pool, the existing memory is
 * returned, it keeps the purpose and the name it had and nothing is logged for the new info.
 */
struct AllocationInfo {
    AllocationInfo() = default;
    AllocationInfo(const memory_purpose allocation_purpose, std::string allocation_name)
        : purpose(allocation_purpose),
          name(std::move(allocation_name)) {}

    memory_purpose purpose = memory_purpose::unknown;
    std::string name = "other:-";
};

}  // namespace intel_npu

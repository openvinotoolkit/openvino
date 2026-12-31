// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>

#include "executor_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"

namespace ov::intel_cpu {

// Philox (TensorFlow alignment) uniform generator shared by RandomUniform and Multinomial.
struct PhiloxUniformAttrs {
    uint64_t global_seed = 0LU;
    uint64_t op_seed = 0LU;
    // true: the executor keeps the position in the Philox sequence between execute() calls, so every call gives new
    // values. false: every execute() starts from the beginning of the sequence.
    bool continue_sequence = false;
};

using PhiloxUniformConfig = executor::Config<PhiloxUniformAttrs>;

// Storage of one min or range value in any output precision. A node keeps it as a member and wraps it into a
// non-owning 1-element Memory.
union PhiloxScalar {
    double f64;
    float f32;
    ov::float16 f16;
    ov::bfloat16 bf16;
    int64_t i64;
    int32_t i32;
    uint32_t u32;
    uint16_t u16;
};

// min and range are 1-element arguments of the output precision (f32, f16, bf16, i32 or i64).
// Values are generated in [min, min + range).
enum PhiloxUniformArgId : uint8_t {
    ARG_PHILOX_MIN = ARG_SRC_0,
    ARG_PHILOX_RANGE = ARG_SRC_1,
    ARG_PHILOX_OUT = ARG_DST_0,
};

}  // namespace ov::intel_cpu

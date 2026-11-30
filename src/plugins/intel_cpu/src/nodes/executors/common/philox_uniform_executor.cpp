// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "philox_uniform_executor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "nodes/executors/common/philox_uniform_executor_base.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/executors/philox_uniform_config.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/element_type_traits.hpp"
#include "openvino/core/type/float16.hpp"
#include "utils/cpp/bit_cast.hpp"

namespace ov::intel_cpu {

namespace {

// Following const values are taken from the original paper:
// https://www.thesalmons.org/john/random123/papers/random123sc11.pdf
constexpr uint32_t CRUSH_RESISTANCE_CONST_LOWER_VALUE = 0x9E3779B9;
constexpr uint32_t CRUSH_RESISTANCE_CONST_UPPER_VALUE = 0xBB67AE85;
constexpr uint64_t STATISTIC_MAXIMIZING_MULTIPLIER_N = 0xD2511F53;
constexpr uint64_t STATISTIC_MAXIMIZING_MULTIPLIER_COUNTER = 0xCD9E8D57;

// Philox algorithm returns 4 elements of RNG sequence per each invocation
constexpr uint64_t PHILOX_GROUP_SIZE = 4LU;

inline void calculateRound(const uint32_t* key, uint32_t* counter, uint32_t* n) {
    uint64_t prod_0 = STATISTIC_MAXIMIZING_MULTIPLIER_N * n[0];
    uint64_t prod_1 = STATISTIC_MAXIMIZING_MULTIPLIER_COUNTER * counter[0];
    n[0] = static_cast<uint32_t>(prod_1 >> 32) ^ n[1] ^ key[0];
    n[1] = static_cast<uint32_t>(prod_1);
    counter[0] = static_cast<uint32_t>(prod_0 >> 32) ^ counter[1] ^ key[1];
    counter[1] = static_cast<uint32_t>(prod_0);
}

inline void raiseKey(uint32_t* key) {
    key[0] += CRUSH_RESISTANCE_CONST_LOWER_VALUE;
    key[1] += CRUSH_RESISTANCE_CONST_UPPER_VALUE;
}

inline void runPhilox(uint64_t key, uint64_t counter, uint64_t n, uint32_t* res) {
    auto* key_32 = reinterpret_cast<uint32_t*>(&key);
    auto* counter_32 = reinterpret_cast<uint32_t*>(&counter);
    auto* n_32 = reinterpret_cast<uint32_t*>(&n);

    // Loop unwarping for better performance
    calculateRound(key_32, counter_32, n_32);
    raiseKey(key_32);
    calculateRound(key_32, counter_32, n_32);
    raiseKey(key_32);
    calculateRound(key_32, counter_32, n_32);
    raiseKey(key_32);
    calculateRound(key_32, counter_32, n_32);
    raiseKey(key_32);
    calculateRound(key_32, counter_32, n_32);
    raiseKey(key_32);
    calculateRound(key_32, counter_32, n_32);
    raiseKey(key_32);
    calculateRound(key_32, counter_32, n_32);
    raiseKey(key_32);
    calculateRound(key_32, counter_32, n_32);
    raiseKey(key_32);
    calculateRound(key_32, counter_32, n_32);
    raiseKey(key_32);
    calculateRound(key_32, counter_32, n_32);

    res[0] = n_32[0];
    res[1] = n_32[1];
    res[2] = counter_32[0];
    res[3] = counter_32[1];
}

inline void convertToOutputTypePhilox(const uint32_t* in, float min, float range, float* out, size_t el_to_copy) {
    for (size_t i = 0LU; i < el_to_copy; i++) {
        uint32_t bits = 0x3f800000 | (in[i] & 0x7fffffU);
        const auto f = ov::intel_cpu::bit_cast<float>(bits);
        out[i] = (f - 1.F) * range + min;
    }
}

inline void convertToOutputTypePhilox(const uint32_t* in, float16 min, float16 range, float16* out, size_t el_to_copy) {
    for (size_t i = 0LU; i < el_to_copy; i++) {
        auto x_uint16 = static_cast<uint16_t>(in[i]);
        uint16_t bits = 0x3c00 | (x_uint16 & 0x03ffU);
        const auto f = ov::intel_cpu::bit_cast<float16>(bits);
        out[i] = (f - static_cast<float16>(1)) * range + min;
    }
}

inline void convertToOutputTypePhilox(const uint32_t* in,
                                      bfloat16 min,
                                      bfloat16 range,
                                      bfloat16* out,
                                      size_t el_to_copy) {
    for (size_t i = 0LU; i < el_to_copy; i++) {
        auto x_uint16 = static_cast<uint16_t>(in[i]);
        uint16_t bits = 0x3f80 | (x_uint16 & 0x7fU);
        const auto f = ov::intel_cpu::bit_cast<bfloat16>(bits);
        out[i] = (f - static_cast<bfloat16>(1)) * range + min;
    }
}

inline void convertToOutputTypePhilox(const uint32_t* in, int32_t min, int32_t range, int32_t* out, size_t el_to_copy) {
    for (size_t i = 0LU; i < el_to_copy; i++) {
        out[i] = static_cast<int32_t>(in[i] % range + min);
    }
}

inline void convertToOutputTypePhilox(const uint32_t* in, int64_t min, int64_t range, int64_t* out, size_t el_to_copy) {
    for (size_t i = 0LU; i < el_to_copy; i++) {
        out[i] = static_cast<int64_t>(((static_cast<uint64_t>(in[i * 2]) << 32) + in[i * 2 + 1]) % range + min);
    }
}

}  // namespace

PhiloxUniformExecutor::PhiloxUniformExecutor(const PhiloxUniformAttrs& attrs,
                                             const MemoryArgs& memory,
                                             ExecutorContext::CPtr context)
    : PhiloxUniformExecutorBase(attrs, memory, std::move(context)) {}

impl_desc_type PhiloxUniformExecutor::implType() const {
    return impl_desc_type::ref_any;
}

size_t PhiloxUniformExecutor::blockElements() const {
    return PHILOX_GROUP_SIZE;
}

void PhiloxUniformExecutor::generate(size_t /*ithr*/,
                                     const ThreadParams& params,
                                     uint8_t* dst,
                                     const void* min,
                                     const void* range,
                                     uint64_t n,
                                     uint64_t counter) const {
    auto work_rest = static_cast<int64_t>(params.work_amount);
    uint32_t res[4];

#define EXEC_CASE(P)                                                                   \
    case element::P: {                                                                 \
        using T = element_type_traits<element::P>::value_type;                         \
        auto* out_t = reinterpret_cast<T*>(dst);                                       \
        const auto min_t = *reinterpret_cast<const T*>(min);                           \
        const auto range_t = *reinterpret_cast<const T*>(range);                       \
        for (; work_rest > 0L; work_rest -= params.step, out_t += params.step) {       \
            runPhilox(m_global_seed, counter, n, res);                                 \
            auto el_to_copy = std::min(params.step, static_cast<uint64_t>(work_rest)); \
            convertToOutputTypePhilox(res, min_t, range_t, out_t, el_to_copy);         \
            if (++n == 0) {                                                            \
                counter++;                                                             \
            }                                                                          \
        }                                                                              \
    } break;

    switch (m_out_prc) {
        EXEC_CASE(f32)
        EXEC_CASE(f16)
        EXEC_CASE(bf16)
        EXEC_CASE(i32)
        EXEC_CASE(i64)
    default:
        OPENVINO_THROW("Unsupported type of Philox uniform generator: ", m_out_prc.to_string());
    }

#undef EXEC_CASE
}

}  // namespace ov::intel_cpu

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "philox_uniform_executor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>

#include "nodes/kernels/x64/jit_kernel_base.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/element_type_traits.hpp"
#include "openvino/core/type/float16.hpp"
#include "utils/cpp/bit_cast.hpp"
#include "utils/general_utils.h"

#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
#    include <cpu/x64/cpu_isa_traits.hpp>

#    include "nodes/kernels/x64/random_uniform.hpp"
#endif

namespace ov::intel_cpu {

// Following const values are taken from the original paper:
// https://www.thesalmons.org/john/random123/papers/random123sc11.pdf
constexpr uint32_t CRUSH_RESISTANCE_CONST_LOWER_VALUE = 0x9E3779B9;
constexpr uint32_t CRUSH_RESISTANCE_CONST_UPPER_VALUE = 0xBB67AE85;
constexpr uint64_t STATISTIC_MAXIMIZING_MULTIPLIER_N = 0xD2511F53;
constexpr uint64_t STATISTIC_MAXIMIZING_MULTIPLIER_COUNTER = 0xCD9E8D57;

// Output elements number threshold to execute on one thread.
constexpr uint64_t PHILOX_PARALLEL_EXECUTION_THRESHOLD = 1000LU;

// Determines how many sequence elements of RNG sequence are skipped between runs.
// 256 is chosen for parity with Tensorflow.
constexpr uint64_t SKIP_CONST = 256LU;

// Philox algorithm returns 4 elements of RNG sequence per each invocation
constexpr uint64_t PHILOX_GROUP_SIZE = 4LU;

namespace {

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

PhiloxUniformExecutor::PhiloxUniformExecutor(const PhiloxUniformConfig& config)
    : m_out_prc(config.out_prc),
      m_global_seed(config.global_seed),
      m_op_seed(config.op_seed) {
    // When both seed values are equal to zero the generated sequence should be non-deterministic.
    if (all_of(0LU, m_global_seed, m_op_seed)) {
        m_global_seed = std::random_device{}();
    }

#if defined(OPENVINO_ARCH_X86_64)
    kernel::random_uniform::PhiloxGeneratorCompileParams jcp;
    jcp.out_data_type = m_out_prc;

    m_jit_kernel = kernel::JitKernel<
        kernel::random_uniform::PhiloxGeneratorCompileParams,
        kernel::random_uniform::PhiloxGeneratorCallArgs>::createInstance<kernel::random_uniform::PhiloxGenerator>(jcp);
#endif  // OPENVINO_ARCH_X86_64
}

impl_desc_type PhiloxUniformExecutor::getJitImplType() const {
#if defined(OPENVINO_ARCH_X86_64)
    if (m_jit_kernel) {
        using namespace dnnl::impl::cpu;
        if (m_jit_kernel->getIsa() == x64::avx512_core) {
            return impl_desc_type::jit_avx512;
        }
        if (m_jit_kernel->getIsa() == x64::avx2) {
            return impl_desc_type::jit_avx2;
        }
        if (m_jit_kernel->getIsa() == x64::sse41) {
            return impl_desc_type::jit_sse42;
        }
    }
#endif  // OPENVINO_ARCH_X86_64
    return impl_desc_type::undef;
}

void PhiloxUniformExecutor::update(uint64_t output_elements_count) {
    m_output_elements_count = output_elements_count;
    m_skip_count = m_output_elements_count * SKIP_CONST;

    if (m_output_elements_count < PHILOX_PARALLEL_EXECUTION_THRESHOLD) {
        m_threads_num = 1;
    } else {
        m_threads_num = parallel_get_max_threads();
    }
    m_thread_params.resize(m_threads_num);

    parallel_nt(m_threads_num, [&](const int ithr, const int nthr) {
        auto& params = m_thread_params[ithr];
        uint64_t start = 0LU;
        uint64_t end = 0LU;

        if (m_jit_kernel) {
#if defined(OPENVINO_ARCH_X86_64)
            const auto block_size = (m_jit_kernel->getVectorLen() / m_out_prc.size()) * 2;
            const auto blocks_num = (m_output_elements_count + block_size - 1) / block_size;
            const auto blocks_per_thr = (blocks_num + nthr - 1) / nthr;

            start = ithr * blocks_per_thr * block_size;
            end = (ithr + 1) * blocks_per_thr * block_size;
#endif  // OPENVINO_ARCH_X86_64
        } else {
            const auto groups_num = (m_output_elements_count + PHILOX_GROUP_SIZE - 1) / PHILOX_GROUP_SIZE;
            const auto groups_per_thr = (groups_num + nthr - 1) / nthr;

            start = ithr * groups_per_thr * PHILOX_GROUP_SIZE;
            end = (ithr + 1) * groups_per_thr * PHILOX_GROUP_SIZE;

            params.step = m_out_prc.size() > 4 ? 2 : 4;
        }

        if (end > m_output_elements_count) {
            end = m_output_elements_count;
        }
        if (start > end) {
            start = end;
        }
        params.work_amount = end - start;
        params.n_shift = start / PHILOX_GROUP_SIZE;
        params.dst_shift = start * m_out_prc.size();
    });
}

PhiloxUniformExecutor::State PhiloxUniformExecutor::execute(void* dst,
                                                            const void* min,
                                                            const void* range,
                                                            const State& prev_state) const {
    uint64_t n_state = prev_state.first;
    uint64_t counter_state = prev_state.second;
    uint64_t counter = counter_state > 0 ? counter_state : m_op_seed;

    auto* dst_u8 = reinterpret_cast<uint8_t*>(dst);

    if (m_jit_kernel) {
#if defined(OPENVINO_ARCH_X86_64)
        parallel_nt(m_threads_num, [&](const int ithr, [[maybe_unused]] const int nthr) {
            const auto& params = m_thread_params[ithr];
            if (params.work_amount == 0LU) {
                return;
            }
            auto n = n_state + params.n_shift;

            kernel::random_uniform::PhiloxGeneratorCallArgs args;

            args.dst_ptr = (dst_u8 + params.dst_shift);
            args.key_ptr = &m_global_seed;
            args.counter_ptr = &counter;
            args.n_ptr = &n;
            args.min_ptr = min;
            args.range_ptr = range;
            args.work_amount = params.work_amount;

            (*m_jit_kernel)(&args);
        });
#endif  // OPENVINO_ARCH_X86_64
    } else {
        auto threadBody = [&](const int ithr, [[maybe_unused]] const int nthr) {
            const auto& params = m_thread_params[ithr];
            if (params.work_amount == 0LU) {
                return;
            }
            auto n = n_state + params.n_shift;
            auto* dst_cur = dst_u8 + params.dst_shift;
            auto work_rest = static_cast<int64_t>(params.work_amount);
            uint32_t res[4];

#define EXEC_CASE(P)                                                                   \
    case element::P: {                                                                 \
        using T = element_type_traits<element::P>::value_type;                         \
        auto* out_t = reinterpret_cast<T*>(dst_cur);                                   \
        const auto min_t = *reinterpret_cast<const T*>(min);                           \
        const auto range_t = *reinterpret_cast<const T*>(range);                       \
        for (; work_rest > 0l; work_rest -= params.step, out_t += params.step) {       \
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
        };

        parallel_nt(m_threads_num, threadBody);
    }

    // Calculate counter values for next run.
    n_state += m_skip_count;
    if (n_state < m_skip_count) {
        counter_state++;
    }

    return {n_state, counter_state};
}

}  // namespace ov::intel_cpu

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "eltwise.hpp"

#include <oneapi/dnnl/dnnl_types.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <common/float16.hpp>
#include <common/primitive_hashing_utils.hpp>
#include <common/utils.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <type_traits>
#include <vector>

#include "cpu/primitive_attr_postops.hpp"
#include "cpu_parallel.hpp"
#include "cpu_types.h"
#include "nodes/executors/eltwise_config.hpp"
#include "nodes/executors/eltwise_executor.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/jit/eltwise.h"
#include "nodes/kernels/jit_eltwise_common.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/reference/divide.hpp"
#include "openvino/reference/erfinv.hpp"
#include "openvino/reference/floor_mod.hpp"
#include "openvino/reference/mod.hpp"
#include "utils/general_utils.h"
#if defined(OPENVINO_ARCH_X86_64)
#    include "openvino/runtime/system_conf.hpp"
#    include "utils/precision_support.h"
#endif

namespace ov::intel_cpu {

size_t EltwiseRefKey::hash() const {
    using namespace dnnl::impl;
    using namespace dnnl::impl::primitive_hashing;
    size_t seed = 0;
    auto hash_combine_eltwiseData = [](size_t seed, const EltwiseData& eltwiseData) {
        seed = hash_combine(seed, eltwiseData.algo);
        seed = hash_combine(seed, eltwiseData.onednnAlgorithm);
        seed = hash_combine(seed, eltwiseData.alpha);
        seed = hash_combine(seed, eltwiseData.beta);
        seed = hash_combine(seed, eltwiseData.gamma);
        seed = hash_combine(seed, eltwiseData.pythondiv);
        return seed;
    };
    std::for_each(eltwise_data.begin(), eltwise_data.end(), [&](const EltwiseData& item) {
        seed = hash_combine_eltwiseData(seed, item);
    });

    seed = get_vector_hash(seed, outBlkDims);
    seed = hash_combine(seed, outPrc.hash());
    for (auto&& item : inpDims) {
        seed = get_vector_hash(seed, item);
    }
    return seed;
}

bool EltwiseRefKey::operator==(const EltwiseRefKey& rhs) const {
    if (inpDims.size() != rhs.inpDims.size()) {
        return false;
    }

    bool result = eltwise_data == rhs.eltwise_data && outPrc == rhs.outPrc;

    if (result) {
        result = result && outBlkDims == rhs.outBlkDims;
        for (size_t i = 0; i < inpDims.size() && result; ++i) {
            result = result && (inpDims[i] == rhs.inpDims[i]);
        }
    }

    return result;
}

static bool isComparisonAlgorithm(Algorithm algorithm) {
    return any_of(algorithm,
                  Algorithm::EltwiseEqual,
                  Algorithm::EltwiseNotEqual,
                  Algorithm::EltwiseGreater,
                  Algorithm::EltwiseGreaterEqual,
                  Algorithm::EltwiseLess,
                  Algorithm::EltwiseLessEqual);
}

static bool isIntegerArithmeticAlgorithm(Algorithm algorithm) {
    const bool isBasicArithmetic =
        any_of(algorithm, Algorithm::EltwiseAdd, Algorithm::EltwiseSubtract, Algorithm::EltwiseMultiply);
#if defined(OPENVINO_ARCH_X86_64)
    return isBasicArithmetic || (!hasAvx2Support() && algorithm == Algorithm::EltwiseSquaredDifference);
#else
    return isBasicArithmetic;
#endif
}

static EltwiseExecutorPtr createRefExecutorByPrecision(const EltwiseRefKey& key) {
    if (key.outPrc == ov::element::i32 && key.eltwise_data.front().algo == Algorithm::EltwiseClamp) {
        OPENVINO_ASSERT(key.eltwise_data.size() == 1 && key.inpDims.size() == 1,
                        "Integer Clamp reference executor does not support fused operations");
        return std::make_shared<EltwiseRefExecutor<int32_t>>(key);
    }
    if (key.outPrc == ov::element::i32 && isComparisonAlgorithm(key.eltwise_data.front().algo)) {
        OPENVINO_ASSERT(key.eltwise_data.size() == 1 && key.inpDims.size() == 2,
                        "Integer comparison reference executor does not support fused operations");
        return std::make_shared<EltwiseRefExecutor<int32_t>>(key);
    }
    if (key.outPrc == ov::element::i32 && isIntegerArithmeticAlgorithm(key.eltwise_data.front().algo)) {
        OPENVINO_ASSERT(key.eltwise_data.size() == 1 && key.inpDims.size() == 2,
                        "Integer arithmetic reference executor does not support fused operations");
        return std::make_shared<EltwiseRefExecutor<int32_t>>(key);
    }
    if (key.eltwise_data.front().algo == Algorithm::EltwiseDivide) {
        if (key.outPrc.is_integral_number() && (key.eltwise_data.size() != 1 || key.inpDims.size() != 2)) {
            OPENVINO_THROW("Integer Divide reference executor does not support fused operations");
        }
        switch (key.outPrc) {
        case ov::element::i8:
            return std::make_shared<EltwiseRefExecutor<int8_t>>(key);
        case ov::element::u8:
            return std::make_shared<EltwiseRefExecutor<uint8_t>>(key);
        case ov::element::i16:
            return std::make_shared<EltwiseRefExecutor<int16_t>>(key);
        case ov::element::u16:
            return std::make_shared<EltwiseRefExecutor<uint16_t>>(key);
        case ov::element::i32:
            return std::make_shared<EltwiseRefExecutor<int32_t>>(key);
        case ov::element::u32:
            return std::make_shared<EltwiseRefExecutor<uint32_t>>(key);
        case ov::element::i64:
            return std::make_shared<EltwiseRefExecutor<int64_t>>(key);
        case ov::element::u64:
            return std::make_shared<EltwiseRefExecutor<uint64_t>>(key);
        default:
            break;
        }
    }

    switch (key.outPrc) {
    case ov::element::i8:
        return std::make_shared<BitwiseRefExecutor<int8_t>>(key);
    case ov::element::u8:
        return std::make_shared<BitwiseRefExecutor<uint8_t>>(key);
    case ov::element::i16:
        return std::make_shared<BitwiseRefExecutor<int16_t>>(key);
    case ov::element::u16:
        return std::make_shared<BitwiseRefExecutor<uint16_t>>(key);
    case ov::element::i32:
        return std::make_shared<BitwiseRefExecutor<int32_t>>(key);
    case ov::element::f16:
        return std::make_shared<EltwiseRefExecutor<dnnl::impl::float16_t>>(key);
    default:
        // Use float reference executor for any other precision
        return std::make_shared<EltwiseRefExecutor<float>>(key);
    }
}

EltwiseExecutorPtr createEltwiseRefExecutor(const std::vector<VectorDims>& inDims,
                                            const VectorDims& outBlkDims,
                                            const ov::element::Type& outPrc,
                                            const ExecutorContext::CPtr& context,
                                            const EltwiseShapeAgnosticData& shapeAgnosticData) {
    EltwiseRefKey key = {inDims, outBlkDims, outPrc, shapeAgnosticData.eltwise_data};

    auto builder = [&](const EltwiseRefKey& key) {
        return createRefExecutorByPrecision(key);
    };

    auto runtimeCache = context->getRuntimeCache();
    const auto result = runtimeCache->getOrCreate(key, builder);
    const auto& executor = result.first;
    OPENVINO_DEBUG_ASSERT(executor, "Failed to create Eltwise reference executor");

    return executor;
}

// EltwiseRefBaseExecutor implementation
template <typename T>
EltwiseRefBaseExecutor<T>::EltwiseRefBaseExecutor(const EltwiseRefKey& key)
    : m_opData(key.eltwise_data.front()),
      m_inpDims(key.inpDims),
      m_inputNum(m_inpDims.size()) {
    initializeDimsAndOffsets(key.outBlkDims);
}

template <typename T>
const VectorDims& EltwiseRefBaseExecutor<T>::getOutDims() const {
    return m_dims;
}

template <typename T>
size_t EltwiseRefBaseExecutor<T>::getBatchDimIdx() const {
    return m_batchDimIdx;
}

template <typename T>
void EltwiseRefBaseExecutor<T>::exec(const jit_eltwise_call_args_ptrs& args_ptrs,
                                     const VectorDims& dims_out,
                                     const CpuParallelPtr& cpu_parallel) {}

template <typename T>
void EltwiseRefBaseExecutor<T>::init_ptr(const jit_eltwise_call_args_ptrs& args_ptrs,
                                         const VectorDims& dims_out,
                                         std::vector<size_t>& counters,
                                         size_t iwork,
                                         std::vector<T>& src_f,
                                         T*& dst_ptr_f) {
    size_t tmp = iwork;
    for (ptrdiff_t j = dims_out.size() - 1; j >= 0; j--) {
        counters[j] = tmp % dims_out[j];
        tmp /= dims_out[j];
    }

    size_t index_in[MAX_ELTWISE_INPUTS] = {0};
    for (size_t i = 0; i < m_inputNum; i++) {
        index_in[i] = 0;
        for (size_t j = 0; j < counters.size(); j++) {
            index_in[i] += counters[j] * m_src_offsets[i][j];
        }
        index_in[i] /= sizeof(T);
    }

    size_t index_out = 0;
    for (size_t j = 0; j < counters.size(); j++) {
        index_out += counters[j] * m_dst_offsets[j];
    }
    index_out /= sizeof(T);

    for (size_t i = 0; i < m_inputNum; i++) {
        src_f[i] = (reinterpret_cast<const T*>(args_ptrs.src_ptr[i]) + index_in[i])[0];
    }
    dst_ptr_f = reinterpret_cast<T*>(args_ptrs.dst_ptr) + index_out;
}

template <typename T>
void EltwiseRefBaseExecutor<T>::initializeDimsAndOffsets(const VectorDims& outBlkDims) {
    OPENVINO_ASSERT(!m_inpDims.empty() && !m_inpDims.front().empty() && !outBlkDims.empty(),
                    "Can not make Eltwise executor from empty input dims array");

    size_t input_size = m_inpDims.front().size();
    m_batchDimIdx = input_size - outBlkDims.size();

    m_dims.resize(input_size, 1);
    for (size_t i = 0; i < outBlkDims.size(); i++) {
        m_dims[m_dims.size() - 1 - i] = outBlkDims[outBlkDims.size() - 1 - i];
    }

    m_fullWorkAmount = 1;
    for (size_t dim : m_dims) {
        m_fullWorkAmount *= dim;
    }

    // Initialize offsets
    m_dst_offsets.resize(input_size, 1);
    offset_out_calc(m_dst_offsets, m_dims);
    for (size_t j = 0; j < input_size; j++) {
        m_dst_offsets[j] *= sizeof(T);
    }

    for (size_t i = 0; i < m_inputNum; i++) {
        m_src_offsets[i].resize(input_size, 1);
        offset_in_calc(m_src_offsets[i], m_inpDims[i], m_dims);
        for (size_t j = 0; j < input_size; j++) {
            m_src_offsets[i][j] *= sizeof(T);
        }
    }
}

template <typename T>
void EltwiseRefBaseExecutor<T>::offset_out_calc(VectorDims& offset, const VectorDims& dims) {
    size_t k = 1;
    for (int i = static_cast<int>(offset.size()) - 1; i >= 0; i--) {
        offset[i] = k;
        k *= dims[i];
    }
}

template <typename T>
void EltwiseRefBaseExecutor<T>::offset_in_calc(VectorDims& offset,
                                               const VectorDims& dims_in,
                                               const VectorDims& dims_out) {
    size_t k = 1;
    for (int i = static_cast<int>(offset.size()) - 1; i >= 0; i--) {
        offset[i] = (dims_in[i] == dims_out[i]) ? k : 0;
        k *= dims_in[i];
    }
}

// EltwiseRefExecutor implementation
template <typename T, typename Enable>
EltwiseRefExecutor<T, Enable>::EltwiseRefExecutor(const EltwiseRefKey& key) : EltwiseRefBaseExecutor<T>(key) {}

template <typename T, typename Enable>
void EltwiseRefExecutor<T, Enable>::exec(const jit_eltwise_call_args_ptrs& args_ptrs,
                                         const VectorDims& dims_out,
                                         const CpuParallelPtr& cpu_parallel) {
    if constexpr (std::is_integral_v<T>) {
        const bool integerClamp = this->m_opData.algo == Algorithm::EltwiseClamp;
        if (integerClamp
                ? this->m_inputNum != 1
                : ((this->m_opData.algo != Algorithm::EltwiseDivide && !isComparisonAlgorithm(this->m_opData.algo) &&
                    !(std::is_same_v<T, int32_t> && isIntegerArithmeticAlgorithm(this->m_opData.algo))) ||
                   this->m_inputNum != 2)) {
            OPENVINO_THROW("Unsupported integer Eltwise reference operation or fused inputs");
        }
        const auto clampBound = [](double bound) {
            return static_cast<T>(std::clamp(static_cast<long double>(bound),
                                             static_cast<long double>(std::numeric_limits<T>::lowest()),
                                             static_cast<long double>(std::numeric_limits<T>::max())));
        };
        const auto lowerBound = clampBound(this->m_opData.alpha);
        const auto upperBound = clampBound(this->m_opData.beta);

        parallel_nt(0, [&](const int ithr, const int nthr) {
            size_t start = 0;
            size_t end = 0;
            splitter(this->m_fullWorkAmount, nthr, ithr, start, end);

            std::vector<size_t> counters(dims_out.size(), 0);
            for (size_t iwork = start; iwork < end; ++iwork) {
                std::vector<T> src_f(this->m_inputNum);
                T* dst_ptr_f = nullptr;
                this->init_ptr(args_ptrs, dims_out, counters, iwork, src_f, dst_ptr_f);
                switch (this->m_opData.algo) {
                case Algorithm::EltwiseAdd:
                case Algorithm::EltwiseSubtract:
                case Algorithm::EltwiseMultiply:
                case Algorithm::EltwiseSquaredDifference: {
                    using Unsigned = std::make_unsigned_t<T>;
                    const auto left = static_cast<Unsigned>(src_f[0]);
                    const auto right = static_cast<Unsigned>(src_f[1]);
                    const auto difference = static_cast<Unsigned>(left - right);
                    Unsigned value = 0;
                    if (this->m_opData.algo == Algorithm::EltwiseAdd) {
                        value = left + right;
                    } else if (this->m_opData.algo == Algorithm::EltwiseSubtract) {
                        value = difference;
                    } else if (this->m_opData.algo == Algorithm::EltwiseMultiply) {
                        value = left * right;
                    } else {
                        value = difference * difference;
                    }
                    std::memcpy(dst_ptr_f, &value, sizeof(value));
                    break;
                }
                case Algorithm::EltwiseClamp:
                    *dst_ptr_f = std::min(std::max(src_f[0], lowerBound), upperBound);
                    break;
                case Algorithm::EltwiseEqual:
                    *dst_ptr_f = src_f[0] == src_f[1];
                    break;
                case Algorithm::EltwiseNotEqual:
                    *dst_ptr_f = src_f[0] != src_f[1];
                    break;
                case Algorithm::EltwiseGreater:
                    *dst_ptr_f = src_f[0] > src_f[1];
                    break;
                case Algorithm::EltwiseGreaterEqual:
                    *dst_ptr_f = src_f[0] >= src_f[1];
                    break;
                case Algorithm::EltwiseLess:
                    *dst_ptr_f = src_f[0] < src_f[1];
                    break;
                case Algorithm::EltwiseLessEqual:
                    *dst_ptr_f = src_f[0] <= src_f[1];
                    break;
                default:
                    *dst_ptr_f = this->m_opData.pythondiv ? ov::reference::func::try_python_div(src_f[0], src_f[1])
                                                          : ov::reference::func::try_div(src_f[0], src_f[1]);
                    break;
                }
            }
        });
    } else {
        execFloatingPoint(args_ptrs, dims_out, cpu_parallel);
    }
}

template <typename T, typename Enable>
template <typename U>
void EltwiseRefExecutor<T, Enable>::execFloatingPoint(const jit_eltwise_call_args_ptrs& args_ptrs,
                                                      const VectorDims& dims_out,
                                                      const CpuParallelPtr& cpu_parallel) {
    static_assert(!std::is_integral_v<U>);
#if defined(OPENVINO_ARCH_X86_64)
    if (!ov::with_cpu_x86_avx2() && this->m_opData.algo == Algorithm::EltwiseClamp) {
        const auto* src = reinterpret_cast<const T*>(args_ptrs.src_ptr[0]);
        auto* dst = reinterpret_cast<T*>(args_ptrs.dst_ptr);
        using BoundType = std::conditional_t<std::is_floating_point_v<T>, T, float>;
        const auto lowerBound = static_cast<T>(static_cast<BoundType>(this->m_opData.alpha));
        const auto upperBound = static_cast<T>(static_cast<BoundType>(this->m_opData.beta));
        cpu_parallel->parallel_for(this->m_fullWorkAmount, [&](size_t index) {
            if (src[index] < lowerBound) {
                dst[index] = lowerBound;
            } else if (src[index] > upperBound) {
                dst[index] = upperBound;
            } else {
                dst[index] = src[index];
            }
        });
        return;
    }
#endif
    // Handle special cases first
    if (this->m_opData.algo == Algorithm::EltwiseLog) {
        const T* src_ptr_f = reinterpret_cast<const T*>(args_ptrs.src_ptr[0]);
        T* dst_ptr_f = reinterpret_cast<T*>(args_ptrs.dst_ptr);
        cpu_parallel->parallel_for(this->m_fullWorkAmount, [&](size_t i) {
            dst_ptr_f[i] = logf(src_ptr_f[i]);
        });
        return;
    }

    if (this->m_opData.algo == Algorithm::EltwisePowerStatic) {
        const T* src_ptr_f = reinterpret_cast<const T*>(args_ptrs.src_ptr[0]);
        T* dst_ptr_f = reinterpret_cast<T*>(args_ptrs.dst_ptr);
        if (this->m_opData.alpha == 2) {
            cpu_parallel->parallel_for(this->m_fullWorkAmount, [&](size_t i) {
                dst_ptr_f[i] =
                    static_cast<T>(static_cast<float>((this->m_opData.beta * src_ptr_f[i] + this->m_opData.gamma) *
                                                      (this->m_opData.beta * src_ptr_f[i] + this->m_opData.gamma)));
            });
        } else {
            cpu_parallel->parallel_for(this->m_fullWorkAmount, [&](size_t i) {
                dst_ptr_f[i] = powf(static_cast<float>(this->m_opData.beta * src_ptr_f[i] + this->m_opData.gamma),
                                    static_cast<float>(this->m_opData.alpha));
            });
        }
        return;
    }

    // Generic execution
    std::shared_ptr<dnnl::impl::cpu::ref_eltwise_scalar_fwd_t> ref_eltwise_injector = nullptr;
    if (this->m_opData.onednnAlgorithm != dnnl::algorithm::undef) {
        ref_eltwise_injector = std::make_shared<dnnl::impl::cpu::ref_eltwise_scalar_fwd_t>(
            static_cast<dnnl_alg_kind_t>(this->m_opData.onednnAlgorithm),
            static_cast<float>(this->m_opData.alpha),
            static_cast<float>(this->m_opData.beta),
            1.0F);
    }

    parallel_nt(0, [&](const int ithr, const int nthr) {
        size_t start = 0;
        size_t end = 0;
        splitter(this->m_fullWorkAmount, nthr, ithr, start, end);

        std::vector<size_t> counters(dims_out.size(), 0);

        for (size_t iwork = start; iwork < end; ++iwork) {
            std::vector<T> src_f(this->m_inputNum);
            T* dst_ptr_f = nullptr;
            this->init_ptr(args_ptrs, dims_out, counters, iwork, src_f, dst_ptr_f);

            switch (this->m_opData.algo) {
            case Algorithm::EltwiseRelu:
            case Algorithm::EltwiseGeluErf:
            case Algorithm::EltwiseGeluTanh:
            case Algorithm::EltwiseElu:
            case Algorithm::EltwiseTanh:
            case Algorithm::EltwiseSigmoid:
            case Algorithm::EltwiseAbs:
            case Algorithm::EltwiseSqrt:
            case Algorithm::EltwiseSoftRelu:
            case Algorithm::EltwiseClamp:
            case Algorithm::EltwiseSwish:
            case Algorithm::EltwiseHswish:
            case Algorithm::EltwiseMish:
            case Algorithm::EltwiseHsigmoid:
            case Algorithm::EltwiseRoundHalfToEven:
            case Algorithm::EltwiseRoundHalfAwayFromZero:
                *dst_ptr_f = ref_eltwise_injector->compute_scalar(src_f[0]);
                break;
            case Algorithm::EltwiseAdd:
                *dst_ptr_f = src_f[0] + src_f[1];
                break;
            case Algorithm::EltwiseMulAdd:
                *dst_ptr_f = src_f[0] * src_f[1] + src_f[2];
                break;
            case Algorithm::EltwiseSubtract:
                *dst_ptr_f = src_f[0] - src_f[1];
                break;
            case Algorithm::EltwiseMultiply:
                *dst_ptr_f = src_f[0] * src_f[1];
                break;
            case Algorithm::EltwiseDivide:
                if constexpr (std::is_integral_v<T>) {
                    *dst_ptr_f = this->m_opData.pythondiv ? ov::reference::func::try_python_div(src_f[0], src_f[1])
                                                          : ov::reference::func::try_div(src_f[0], src_f[1]);
                } else {
                    *dst_ptr_f = src_f[0] / src_f[1];
                }
                break;
            case Algorithm::EltwiseCeiling:
                *dst_ptr_f = ceilf(src_f[0]);
                break;
            case Algorithm::EltwiseFloor:
                *dst_ptr_f = floorf(src_f[0]);
                break;
            case Algorithm::EltwiseNegative:
                *dst_ptr_f = -src_f[0];
                break;
            case Algorithm::EltwiseFloorMod:
                if constexpr (std::is_integral_v<T>) {
                    *dst_ptr_f = ov::reference::func::floor_mod(src_f[0], src_f[1]);
                } else {
                    *dst_ptr_f = src_f[0] - floorf(src_f[0] / src_f[1]) * src_f[1];
                }
                break;
            case Algorithm::EltwiseMod:
                if constexpr (std::is_integral_v<T>) {
                    *dst_ptr_f = ov::reference::func::mod(src_f[0], src_f[1]);
                } else {
                    *dst_ptr_f = src_f[0] - truncf(src_f[0] / src_f[1]) * src_f[1];
                }
                break;
            case Algorithm::EltwiseMaximum:
                *dst_ptr_f = std::max(src_f[0], src_f[1]);
                break;
            case Algorithm::EltwiseMinimum:
                *dst_ptr_f = std::min(src_f[0], src_f[1]);
                break;
            case Algorithm::EltwiseExp:
                *dst_ptr_f = expf(src_f[0]);
                break;
            case Algorithm::EltwiseSquaredDifference:
                *dst_ptr_f = powf((src_f[0] - src_f[1]), 2.F);
                break;
            case Algorithm::EltwisePowerDynamic:
                *dst_ptr_f = powf(src_f[0], src_f[1]);
                break;
            case Algorithm::EltwiseEqual:
                *dst_ptr_f = src_f[0] == src_f[1];
                break;
            case Algorithm::EltwiseNotEqual:
                *dst_ptr_f = src_f[0] != src_f[1];
                break;
            case Algorithm::EltwiseGreater:
                *dst_ptr_f = src_f[0] > src_f[1];
                break;
            case Algorithm::EltwiseGreaterEqual:
                *dst_ptr_f = src_f[0] >= src_f[1];
                break;
            case Algorithm::EltwiseLess:
                *dst_ptr_f = src_f[0] < src_f[1];
                break;
            case Algorithm::EltwiseLessEqual:
                *dst_ptr_f = src_f[0] <= src_f[1];
                break;
            case Algorithm::EltwiseLogicalAnd:
                *dst_ptr_f = src_f[0] && src_f[1];
                break;
            case Algorithm::EltwiseLogicalOr:
                *dst_ptr_f = src_f[0] || src_f[1];
                break;
            case Algorithm::EltwiseLogicalXor:
#ifdef _MSC_VER
#    pragma warning(push)
#    pragma warning(disable : 4244)
#endif
                *dst_ptr_f = static_cast<T>((src_f[0] || src_f[1]) - (src_f[0] && src_f[1]));
#ifdef _MSC_VER
#    pragma warning(pop)
#endif
                break;
            case Algorithm::EltwiseLogicalNot:
                *dst_ptr_f = !src_f[0];
                break;
            case Algorithm::EltwisePrelu:
                *dst_ptr_f = src_f[0] > 0 ? src_f[0] : static_cast<T>(src_f[0] * src_f[1]);
                break;
            case Algorithm::EltwiseErf:
                *dst_ptr_f = std::erf(src_f[0]);
                break;
            case Algorithm::EltwiseSoftSign:
                *dst_ptr_f = src_f[0] / (1 + std::fabs(src_f[0]));
                break;
            case Algorithm::EltwiseErfInv:
                *dst_ptr_f = static_cast<T>(ov::reference::func::erfinv(static_cast<float>(src_f[0])));
                break;
            // @todo implement proper isinfinite for non-float precisions
            case Algorithm::EltwiseIsFinite:
                *dst_ptr_f = std::isfinite(static_cast<float>(src_f[0]));
                break;
            case Algorithm::EltwiseIsInf:
                *dst_ptr_f = (this->m_opData.alpha && (src_f[0] == -std::numeric_limits<T>::infinity())) ||
                             (this->m_opData.beta && (src_f[0] == std::numeric_limits<T>::infinity()));
                break;
            case Algorithm::EltwiseIsNaN:
                *dst_ptr_f = std::isnan(src_f[0]);
                break;
            case Algorithm::EltwiseSelect:
                *dst_ptr_f = src_f[0] ? src_f[1] : src_f[2];
                break;
            default:
                OPENVINO_THROW("Unsupported operation type for Eltwise executor");
            }
        }
    });
}

template <typename T, typename Enable>
bool EltwiseRefExecutor<T, Enable>::supports([[maybe_unused]] const EltwiseConfig& config) {
    return true;
}

// BitwiseRefExecutor implementation
template <typename T, typename Enable>
BitwiseRefExecutor<T, Enable>::BitwiseRefExecutor(const EltwiseRefKey& key) : EltwiseRefBaseExecutor<T>(key) {}

template <typename T, typename Enable>
void BitwiseRefExecutor<T, Enable>::exec(const jit_eltwise_call_args_ptrs& args_ptrs,
                                         const VectorDims& dims_out,
                                         [[maybe_unused]] const CpuParallelPtr& cpu_parallel) {
    parallel_nt(0, [&](const int ithr, const int nthr) {
        size_t start = 0;
        size_t end = 0;
        splitter(this->m_fullWorkAmount, nthr, ithr, start, end);

        std::vector<size_t> counters(dims_out.size(), 0);

        for (size_t iwork = start; iwork < end; ++iwork) {
            std::vector<T> src_f(this->m_inputNum);
            T* dst_ptr_f = nullptr;
            this->init_ptr(args_ptrs, dims_out, counters, iwork, src_f, dst_ptr_f);

            switch (this->m_opData.algo) {
            case Algorithm::EltwiseBitwiseAnd:
                *dst_ptr_f = src_f[0] & src_f[1];
                break;
            case Algorithm::EltwiseBitwiseNot:
                *dst_ptr_f = ~src_f[0];
                break;
            case Algorithm::EltwiseBitwiseOr:
                *dst_ptr_f = src_f[0] | src_f[1];
                break;
            case Algorithm::EltwiseBitwiseXor:
                *dst_ptr_f = src_f[0] ^ src_f[1];
                break;
            case Algorithm::EltwiseBitwiseLeftShift:
                *dst_ptr_f = src_f[0] << src_f[1];
                break;
            case Algorithm::EltwiseBitwiseRightShift:
                *dst_ptr_f = src_f[0] >> src_f[1];
                break;
            default:
                OPENVINO_THROW("Unsupported operation type for Bitwise Eltwise executor: ",
                               algToString(this->m_opData.algo));
            }
        }
    });
}

template <typename T, typename Enable>
bool BitwiseRefExecutor<T, Enable>::isSupportedConfiguration(const EltwiseConfig& config) {
    const auto algorithm = config.attrs.data.algo;
    return any_of(algorithm,
                  Algorithm::EltwiseBitwiseAnd,
                  Algorithm::EltwiseBitwiseNot,
                  Algorithm::EltwiseBitwiseOr,
                  Algorithm::EltwiseBitwiseXor,
                  Algorithm::EltwiseBitwiseLeftShift,
                  Algorithm::EltwiseBitwiseRightShift);
}

// Explicit template instantiations
template class EltwiseRefBaseExecutor<float>;
template class EltwiseRefBaseExecutor<dnnl::impl::float16_t>;
template class EltwiseRefBaseExecutor<int8_t>;
template class EltwiseRefBaseExecutor<uint8_t>;
template class EltwiseRefBaseExecutor<int16_t>;
template class EltwiseRefBaseExecutor<uint16_t>;
template class EltwiseRefBaseExecutor<int32_t>;

template class EltwiseRefExecutor<float>;
template class EltwiseRefExecutor<dnnl::impl::float16_t>;
template class EltwiseRefExecutor<int8_t>;
template class EltwiseRefExecutor<uint8_t>;
template class EltwiseRefExecutor<int16_t>;
template class EltwiseRefExecutor<uint16_t>;
template class EltwiseRefExecutor<int32_t>;
template class EltwiseRefExecutor<uint32_t>;
template class EltwiseRefExecutor<int64_t>;
template class EltwiseRefExecutor<uint64_t>;

template class BitwiseRefExecutor<int8_t>;
template class BitwiseRefExecutor<uint8_t>;
template class BitwiseRefExecutor<int16_t>;
template class BitwiseRefExecutor<uint16_t>;
template class BitwiseRefExecutor<int32_t>;

}  // namespace ov::intel_cpu

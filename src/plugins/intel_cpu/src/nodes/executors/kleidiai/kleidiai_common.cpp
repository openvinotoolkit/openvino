// Copyright (C) 2026 FUJITSU LIMITED
// SPDX-License-Identifier: Apache-2.0
//
#include "kleidiai_common.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <variant>
#include <vector>

#include "arm_neon.h"
#include "cpu_memory.h"
#include "cpu_types.h"
#include "kai/kai_common.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_qsi4cxp_qs4cxs1s0.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "nodes/executors/acl/acl_fullyconnected_utils.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/arm_isa_support.h"
#include "utils/cpu_utils.hpp"
#include "utils/debug_capabilities.h"
#include "utils/precision_support.h"

// Headers for F32 KAI kernels
#include "kai/ukernels/matmul/matmul_clamp_f32_f32_f32p/kai_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_f32_f32p/kai_matmul_clamp_f32_f32_f32p_interface.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_f32p8x1biasf32_f32_f32_neon.h"

// Headers for INT8 KAI kernels
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp_qsi8cxp_interface.h"
#include "kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_qsi8cxp_qsi8cx_neon.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi8cxp_qsi8cx_neon.h"

// Headers for INT4 KAI kernels
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp_qsi4cxp_interface.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0.h"

// Headers for INT4 group symmetric KAI kernels
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp_qsi4c32p_interface.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_qsi4c32p_qsu4c32s1s0.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0.h"

// Headers for INT4 group asymmetric KAI kernels
#include "kai/ukernels/matmul/matmul_clamp_f32_qsi8d32p_qai4c32p/kai_matmul_clamp_f32_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qsi8d32p_qai4c32p/kai_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qsi8d32p_qai4c32p/kai_matmul_clamp_f32_qsi8d32p_qai4c32p_interface.h"
#include "kai/ukernels/matmul/pack/kai_lhs_quant_pack_qsi8d32pscalef32_f32_neon.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qai4c32p_qau4c32s0s1_f32_f32_f32_neon.h"

// Headers for INT4 group symmetric KAI kernels [F16]
#include "kai/ukernels/matmul/matmul_clamp_f16_qsi8d32p_qai4c32p/kai_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod.h"
#include "kai/ukernels/matmul/matmul_clamp_f16_qsi8d32p_qai4c32p/kai_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm.h"
#include "kai/ukernels/matmul/matmul_clamp_f16_qsi8d32p_qai4c32p/kai_matmul_clamp_f16_qsi8d32p_qai4c32p_interface.h"
#include "kai/ukernels/matmul/pack/kai_lhs_quant_pack_qsi8d32pscalef32_f16_neon.h"

// Headers for F16 KAI kernels
#include "kai/ukernels/matmul/matmul_clamp_f16_f16_f16p/kai_matmul_clamp_f16_f16_f16p16x1biasf16_6x16x8_neon_mla.h"
#include "kai/ukernels/matmul/matmul_clamp_f16_f16_f16p/kai_matmul_clamp_f16_f16_f16p_interface.h"
#include "kai/ukernels/matmul/pack/kai_rhs_pack_kxn_f16p16x1biasf16_f16_f16_neon.h"

// Headers for INT8 KAI kernels [F16]
#include "kai/ukernels/matmul/matmul_clamp_f16_qai8dxp_qsi8cxp/kai_matmul_clamp_f16_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod.h"
#include "kai/ukernels/matmul/matmul_clamp_f16_qai8dxp_qsi8cxp/kai_matmul_clamp_f16_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm.h"
#include "kai/ukernels/matmul/matmul_clamp_f16_qai8dxp_qsi8cxp/kai_matmul_clamp_f16_qai8dxp_qsi8cxp_interface.h"
#include "kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f16_neon.h"

// Headers for INT4 KAI kernels [F16]
#include "kai/ukernels/matmul/matmul_clamp_f16_qai8dxp_qsi4cxp/kai_matmul_clamp_f16_qai8dxp1x8_qsi4cxp4x8_1x4_neon_dotprod.h"
#include "kai/ukernels/matmul/matmul_clamp_f16_qai8dxp_qsi4cxp/kai_matmul_clamp_f16_qai8dxp4x8_qsi4cxp4x8_16x4_neon_i8mm.h"
#include "kai/ukernels/matmul/matmul_clamp_f16_qai8dxp_qsi4cxp/kai_matmul_clamp_f16_qai8dxp_qsi4cxp_interface.h"

#define KAI_KERNEL_SUPPORTS(condition, failure_reason)    \
    do {                                                  \
        if (!(condition)) {                               \
            return std::make_pair(false, failure_reason); \
        }                                                 \
    } while (0);

// Register one KernelTag for each common KAI uKernel Interface
#define REGISTER_KERNEL(KernelTag)                                                                      \
    {&uKernel<KernelTag>::supports,                                                                     \
     [](size_t N, size_t K, const MemoryArgs& memory, MemoryPtr& rhsPackedMem, MemoryPtr& lhsPackedMem) \
         -> std::unique_ptr<uKernelBase> {                                                              \
         return std::make_unique<uKernel<KernelTag>>(N, K, memory, rhsPackedMem, lhsPackedMem);         \
     }}

namespace ov::intel_cpu::kai_common {
inline constexpr float FLOAT_MAX = std::numeric_limits<float>::max();
inline constexpr float FLOAT_MIN = (-std::numeric_limits<float>::max());

class uKernelBase;
template <KAIKernelTag tag>
class uKernel;

auto isAsymmetricQuantizationEnabled = [](const FCConfig& config) {
    const auto zp = config.descs.find(ARG_WEI | ARG_ATTR_ZERO_POINTS);
    return zp != config.descs.end() && zp->second != nullptr && !zp->second->empty();
};

auto isGroupQuantizationEnabled = [](const FCConfig& config) {
    const auto scalesDesc = config.descs.find(ARG_WEI | ARG_ATTR_SCALES);
    if (scalesDesc == config.descs.end() || scalesDesc->second == nullptr || scalesDesc->second->empty()) {
        return false;
    }
    auto scales = scalesDesc->second->getShape().getStaticDims();
    if (scales.size() == 1) {
        return false;
    }
    return (scales[1] > 1);
};

// Whether the weights carry scales: quantized kernels require them, the float kernels cannot apply them.
const auto hasWeightScales = [](const FCConfig& config) {
    const auto scales = config.descs.find(ARG_WEI | ARG_ATTR_SCALES);
    return scales != config.descs.end() && scales->second != nullptr && !scales->second->empty();
};

uKernelBase::uKernelBase(size_t N, size_t K, const MemoryArgs& memory, MemoryPtr& rhsPackedMem, MemoryPtr& lhsPackedMem)
    : N(N),
      K(K),
      memory(memory),
      rhsPackedMem(rhsPackedMem),
      lhsPackedMem(lhsPackedMem) {}

float* uKernelBase::getBiasAsFloat(std::vector<float>& biasMem) {
    if (memory.at(ARG_BIAS)->getDesc().empty()) {
        biasMem = std::vector<float>(N, 0);
        return biasMem.data();
    } else if (memory.at(ARG_BIAS)->getDescPtr()->getPrecision() == element::f32) {
        return memory.at(ARG_BIAS)->getDataAs<float>();
    } else if (memory.at(ARG_BIAS)->getDescPtr()->getPrecision() == element::f16) {
        auto* biasf16ptr = static_cast<float16_t*>(memory.at(ARG_BIAS)->getData());
        biasMem.resize(N);
        for (size_t i = 0; i < N; ++i) {
            biasMem[i] = biasf16ptr[i];
        }
        return biasMem.data();
    } else {
        OPENVINO_THROW_NOT_IMPLEMENTED(" BIAS are expected in F32 or F16 ");
    }
}

float* uKernelBase::getScalesAsFloat(std::vector<float>& scalesMem, bool isTransposed) {
    if (memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDesc().empty()) {
        OPENVINO_THROW_NOT_IMPLEMENTED("Received Empty Scales");
    }
    float* retVal = nullptr;
    if (memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDescPtr()->getPrecision() == element::f16) {
        auto* scalesF16Ptr = static_cast<float16_t*>(memory.at(ARG_WEI | ARG_ATTR_SCALES)->getData());
        size_t scalesTotalDim = memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDescPtr()->getShape().getElementsCount();
        scalesMem.resize(scalesTotalDim);
        for (size_t i = 0; i < scalesTotalDim; ++i) {
            scalesMem[i] = scalesF16Ptr[i];
        }
        retVal = scalesMem.data();
    } else if (memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDescPtr()->getPrecision() == element::f32) {
        retVal = memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDataAs<float>();
    } else {
        OPENVINO_THROW_NOT_IMPLEMENTED(" Scales are expected in F32 or F16 ");
    }
    auto scales = memory.at(ARG_WEI | ARG_ATTR_SCALES)->getShape().getStaticDims();
    bool isGroupWise = scales.size() > 1 && scales[1] > 1;
    std::vector<float> transposedScales;
    if (isTransposed && isGroupWise) {
        const auto numGroups = memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDesc().getShape().getStaticDims()[1];
        transposedScales.resize(N * numGroups);
        for (size_t g = 0; g < numGroups; ++g) {
            for (size_t n = 0; n < N; ++n) {
                transposedScales[n * numGroups + g] = retVal[g * N + n];
            }
        }
        scalesMem = std::move(transposedScales);
        return scalesMem.data();
    }
    return retVal;
}

template <>
class uKernel<KAIKernelTag::I4_NEON_GROUP_ASYM_F16> : public uKernelBase {
private:
    size_t nr, kr, sr;
    using uKernelInterfaceType = kai_matmul_clamp_f16_qsi8d32p_qai4c32p_ukernel;

    // GEMV kernel (mr = 1): used when M = 1 or I8MM is unavailable
    static constexpr uKernelInterfaceType dotprodInterface{
        kai_get_m_step_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_n_step_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_mr_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_nr_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_kr_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_sr_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_run_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod};

    // use i8mm GEMM kernel when M > 1 and i8mm is available
    static constexpr uKernelInterfaceType i8mmInterface{
        kai_get_m_step_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_n_step_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_mr_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_nr_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_kr_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_sr_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_lhs_packed_offset_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_rhs_packed_offset_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_dst_offset_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_dst_size_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_run_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm};

    size_t group_size = 0;

    static const uKernelInterfaceType& getuKernelInterface(size_t M) {
        return (M > 1 && hasArmISASupport(ArmISA::I8MM)) ? i8mmInterface : dotprodInterface;
    }

public:
    uKernel(size_t N, size_t K, const MemoryArgs& memory, MemoryPtr& rhsPackedMem, MemoryPtr& lhsPackedMem)
        : uKernelBase(N, K, memory, rhsPackedMem, lhsPackedMem) {
        OPENVINO_ASSERT(dotprodInterface.get_nr() == i8mmInterface.get_nr());
        nr = dotprodInterface.get_nr();
        OPENVINO_ASSERT(dotprodInterface.get_kr() == i8mmInterface.get_kr());
        kr = dotprodInterface.get_kr();
        OPENVINO_ASSERT(dotprodInterface.get_sr() == i8mmInterface.get_sr());
        sr = dotprodInterface.get_sr();

        const auto scalesDims = memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDesc().getShape().getDims();
        this->group_size = K / scalesDims[1];
    }

    static std::pair<bool, std::string> supports(const FCConfig& config, size_t K) {
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_SRC)->getPrecision() == ov::element::f16, "Source must be f16.")
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_WEI)->getPrecision() == ov::element::u4, "Weights must be u4.")
        const auto scalesIt = config.descs.find(ARG_WEI | ARG_ATTR_SCALES);
        KAI_KERNEL_SUPPORTS(scalesIt != config.descs.end() && scalesIt->second != nullptr && !scalesIt->second->empty(),
                            "Quantized weights require scales.")
        KAI_KERNEL_SUPPORTS(isGroupQuantizationEnabled(config), "Group kernel requires group quantization.")
        const auto scalesDims = scalesIt->second->getShape().getDims();
        KAI_KERNEL_SUPPORTS(K % scalesDims[1] == 0, "Invalid scales shape for group quantization.")
        const auto gs = K / scalesDims[1];
        KAI_KERNEL_SUPPORTS(gs % 32 == 0, "Group size must be a multiple of 32. Got " + std::to_string(gs) + ".")
        KAI_KERNEL_SUPPORTS(isAsymmetricQuantizationEnabled(config),
                            "INT4 asymmetric group quantization requires weight zero-points.")
        const auto zpDesc = config.descs.at(ARG_WEI | ARG_ATTR_ZERO_POINTS);
        KAI_KERNEL_SUPPORTS(zpDesc->getShape().getDims() == scalesDims,
                            "Zero-point and scale tensors must have the same shape.")
        const auto zpPrec = zpDesc->getPrecision();
        KAI_KERNEL_SUPPORTS(zpPrec == ov::element::u4, "INT4 asymmetric group KleidiAI kernel expects u4 zero-points.")
        KAI_KERNEL_SUPPORTS(!config.attrs.weightsNonTransposed,
                            "INT4 asymmetric group kernel supports only NxK weights.")

        return std::make_pair(true, " ");
    }

    size_t getRHSPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_nxk_qai4c32p_qau4c32s0s1_f32_f32_f32_neon(N, K, nr, kr, group_size);
    }

    void packWeights(const MemoryArgs& memory, bool isTransposed) override {
        MemoryCPtr weightsMemory = memory.at(ARG_WEI);

        std::vector<float> biasTemporaryMem, scaleTemporaryMem;
        float* biasPtr = getBiasAsFloat(biasTemporaryMem);
        float* scalePtr = getScalesAsFloat(scaleTemporaryMem, isTransposed);

        MemoryCPtr rhsZeroPointsMem = memory.at(ARG_WEI | ARG_ATTR_ZERO_POINTS);
        OPENVINO_ASSERT(!isTransposed, "ASYM qai4c32p path currently supports non-transposed NxK weights.");

        const size_t groups_per_row = K / group_size;
        const size_t num_zero_points = N * groups_per_row;
        const size_t weight_bytes = N * K / 2;

        const auto* rhs_qau4_s1s0 = weightsMemory->getDataAs<uint8_t>();

        std::vector<uint8_t> rhs_qau4_s0s1(weight_bytes);
        for (size_t i = 0; i < weight_bytes; ++i) {
            const uint8_t b = rhs_qau4_s1s0[i];

            rhs_qau4_s0s1[i] = static_cast<uint8_t>(((b & 0x0FU) << 4) | ((b & 0xF0U) >> 4));
        }

        // Read a logical U4 value from OpenVINO's packed s1s0 storage.
        auto read_u4_s1s0 = [](const uint8_t* data, size_t index) -> uint8_t {
            const uint8_t b = data[index / 2];

            return (index & 1U) ? ((b >> 4) & 0x0FU) : (b & 0x0FU);
        };

        const auto* zp_qau4_s1s0 = rhsZeroPointsMem->getDataAs<uint8_t>();

        std::vector<float> zero_points_f32(num_zero_points);
        for (size_t i = 0; i < num_zero_points; ++i) {
            const int32_t zp_signed = static_cast<int32_t>(read_u4_s1s0(zp_qau4_s1s0, i)) - 8;

            zero_points_f32[i] = -static_cast<float>(zp_signed) * scalePtr[i];
        }

        kai_rhs_pack_nxk_qai4c32p_params params{};
        params.lhs_zero_point = 1;
        params.rhs_zero_point = 8;

        kai_run_rhs_pack_nxk_qai4c32p_qau4c32s0s1_f32_f32_f32_neon(1,
                                                                   N,
                                                                   K,
                                                                   nr,
                                                                   kr,
                                                                   sr,
                                                                   group_size,
                                                                   rhs_qau4_s0s1.data(),
                                                                   zero_points_f32.data(),
                                                                   biasPtr,
                                                                   scalePtr,
                                                                   rhsPackedMem->getData(),
                                                                   0,
                                                                   &params);
    }

    [[nodiscard]] KAIKernelTag getKernelTag() const override {
        return KAIKernelTag::I4_NEON_GROUP_ASYM_F16;
    }

    [[nodiscard]] size_t getMStep(size_t m) const override {
        return getuKernelInterface(m).get_m_step();
    }

    size_t getLHSPackedSize(size_t m) override {
        const auto& ukernel = getuKernelInterface(m);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qsi8d32pscalef32_f16_neon(m_step, K, group_size, mr, kr, sr);
        return ((m + m_step - 1) / m_step) * packedlhs_block_in_bytes;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        auto* lhs = srcMem->getDataAs<float16_t>();
        auto* dst = dstMem->getDataAs<float16_t>();

        auto* lhs_packed = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed = rhsPackedMem->getDataAs<int8_t>();

        const auto& ukernel = getuKernelInterface(M);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t n_step = ukernel.get_n_step();
        const size_t m_blocks = (M + m_step - 1) / m_step;
        const size_t n_blocks = (N + n_step - 1) / n_step;
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qsi8d32pscalef32_f16_neon(m_step, K, group_size, mr, kr, sr);

        const size_t lhs_stride = K * sizeof(float16_t);
        const size_t dst_stride_row = N * sizeof(float16_t);
        const size_t dst_stride_col = sizeof(float16_t);

        ParallelNestingContext nested_context;

        cpu_parallel->parallel_for(m_blocks, [&](size_t m_blk) {
            const size_t m_start = m_blk * m_step;
            const size_t m_iter = std::min(M - m_start, m_step);

            auto* lhs_packed_block = lhs_packed + m_blk * packedlhs_block_in_bytes;

            kai_run_lhs_quant_pack_qsi8d32pscalef32_f16_neon(m_iter,
                                                             K,
                                                             group_size,
                                                             mr,
                                                             kr,
                                                             sr,
                                                             0,
                                                             lhs + m_start * K,
                                                             lhs_stride,
                                                             lhs_packed_block);

            cpu_parallel->parallel_for(n_blocks, [&](size_t n_blk) {
                const size_t n_start = n_blk * n_step;
                const size_t n_iter = std::min(N - n_start, n_step);

                const size_t rhs_packed_offset = ukernel.get_rhs_packed_offset(n_start, K, group_size);
                const size_t dst_offset = ukernel.get_dst_offset(m_start, n_start, dst_stride_row);

                const auto* rhs_ptr = static_cast<const void*>(rhs_packed + rhs_packed_offset);
                auto* dst_ptr = dst + dst_offset / sizeof(float16_t);

                ukernel.run_matmul(m_iter,
                                   n_iter,
                                   K,
                                   group_size,
                                   lhs_packed_block,
                                   rhs_ptr,
                                   dst_ptr,
                                   dst_stride_row,
                                   dst_stride_col,
                                   -65504.0F,
                                   65504.0F);
            });
        });
    }
};

// f16 kernel for symmetric INT4 group weights. KleidiAI has no f16 kernel for symmetric int4 group weights, so it runs
// the asymmetric one (qsi8d32p_qai4c32p): i4 + 8 is a u4 weight with zero-point 8, which leaves no zero-point term.
template <>
class uKernel<KAIKernelTag::I4_NEON_GROUP_SYM_F16> : public uKernelBase {
private:
    size_t nr, kr, sr;
    using uKernelInterfaceType = kai_matmul_clamp_f16_qsi8d32p_qai4c32p_ukernel;

    // GEMV kernel (mr = 1): used when M = 1 or I8MM is unavailable
    static constexpr uKernelInterfaceType dotprodInterface{
        kai_get_m_step_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_n_step_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_mr_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_nr_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_kr_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_sr_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_run_matmul_clamp_f16_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod};

    // use i8mm GEMM kernel when M > 1 and i8mm is available
    static constexpr uKernelInterfaceType i8mmInterface{
        kai_get_m_step_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_n_step_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_mr_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_nr_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_kr_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_sr_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_lhs_packed_offset_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_rhs_packed_offset_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_dst_offset_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_dst_size_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_run_matmul_clamp_f16_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm};

    size_t group_size = 0;

    static const uKernelInterfaceType& getuKernelInterface(size_t M) {
        return (M > 1 && hasArmISASupport(ArmISA::I8MM)) ? i8mmInterface : dotprodInterface;
    }

public:
    uKernel(size_t N, size_t K, const MemoryArgs& memory, MemoryPtr& rhsPackedMem, MemoryPtr& lhsPackedMem)
        : uKernelBase(N, K, memory, rhsPackedMem, lhsPackedMem) {
        OPENVINO_ASSERT(dotprodInterface.get_nr() == i8mmInterface.get_nr());
        nr = dotprodInterface.get_nr();
        OPENVINO_ASSERT(dotprodInterface.get_kr() == i8mmInterface.get_kr());
        kr = dotprodInterface.get_kr();
        OPENVINO_ASSERT(dotprodInterface.get_sr() == i8mmInterface.get_sr());
        sr = dotprodInterface.get_sr();

        const auto scalesDims = memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDesc().getShape().getDims();
        this->group_size = K / scalesDims[1];
    }

    static std::pair<bool, std::string> supports(const FCConfig& config, size_t K) {
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_SRC)->getPrecision() == ov::element::f16, "Source must be f16.")
        KAI_KERNEL_SUPPORTS(hasHardwareSupport(ov::element::f16), "Requires Arm FP16 arithmetic support.")
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_WEI)->getPrecision() == ov::element::i4, "Weights must be i4.")
        KAI_KERNEL_SUPPORTS(hasWeightScales(config), "Quantized weights require scales.")
        KAI_KERNEL_SUPPORTS(isGroupQuantizationEnabled(config), "Group kernel requires group quantization.")
        const auto scalesDims = config.descs.at(ARG_WEI | ARG_ATTR_SCALES)->getShape().getDims();
        KAI_KERNEL_SUPPORTS(K % scalesDims[1] == 0, "Invalid scales shape for group quantization.")
        const auto gs = K / scalesDims[1];
        KAI_KERNEL_SUPPORTS(gs % 32 == 0, "Group size must be a multiple of 32. Got " + std::to_string(gs) + ".")
        KAI_KERNEL_SUPPORTS(!isAsymmetricQuantizationEnabled(config),
                            "Symmetric group kernel does not support zero-points.")

        return std::make_pair(true, " ");
    }

    size_t getRHSPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_nxk_qai4c32p_qau4c32s0s1_f32_f32_f32_neon(N, K, nr, kr, group_size);
    }

    void packWeights(const MemoryArgs& memory, bool isTransposed) override {
        std::vector<float> biasTemporaryMem, scaleTemporaryMem;
        float* biasPtr = getBiasAsFloat(biasTemporaryMem);
        float* scalePtr = getScalesAsFloat(scaleTemporaryMem, isTransposed);

        // i4 + 8 (flip the sign bit of both nibbles), with the nibbles swapped from OpenVINO's s1s0 order to s0s1.
        const auto* rhs_qsi4_s1s0 = memory.at(ARG_WEI)->getDataAs<const uint8_t>();
        std::vector<uint8_t> rhs_qau4_s0s1(N * K / 2);
        if (isTransposed) {
            // The packer takes N×K only: each output byte takes rows k and k + 1 of the K×N weights.
            const auto nibble = [&](size_t i) {
                return static_cast<uint8_t>((rhs_qsi4_s1s0[i / 2] >> (4 * (i % 2))) & 0x0FU);
            };
            for (size_t n = 0; n < N; ++n) {
                for (size_t k = 0; k < K; k += 2) {
                    const auto b = static_cast<uint8_t>((nibble(k * N + n) << 4) | nibble((k + 1) * N + n));
                    rhs_qau4_s0s1[(n * K + k) / 2] = static_cast<uint8_t>(b ^ 0x88U);
                }
            }
        } else {
            for (size_t i = 0; i < rhs_qau4_s0s1.size(); ++i) {
                const auto b = static_cast<uint8_t>(rhs_qsi4_s1s0[i] ^ 0x88U);
                rhs_qau4_s0s1[i] = static_cast<uint8_t>(((b & 0x0FU) << 4) | ((b & 0xF0U) >> 4));
            }
        }
        // Zero-point 8 is the packer's rhs_zero_point, so no zero-point term is left.
        const std::vector<float> zero_points(N * (K / group_size), 0.0F);

        kai_rhs_pack_nxk_qai4c32p_params params{};
        params.lhs_zero_point = 1;
        params.rhs_zero_point = 8;
        kai_run_rhs_pack_nxk_qai4c32p_qau4c32s0s1_f32_f32_f32_neon(1,
                                                                   N,
                                                                   K,
                                                                   nr,
                                                                   kr,
                                                                   sr,
                                                                   group_size,
                                                                   rhs_qau4_s0s1.data(),
                                                                   zero_points.data(),
                                                                   biasPtr,
                                                                   scalePtr,
                                                                   rhsPackedMem->getData(),
                                                                   0,
                                                                   &params);
    }

    [[nodiscard]] KAIKernelTag getKernelTag() const override {
        return KAIKernelTag::I4_NEON_GROUP_SYM_F16;
    }

    [[nodiscard]] size_t getMStep(size_t m) const override {
        return getuKernelInterface(m).get_m_step();
    }

    size_t getLHSPackedSize(size_t m) override {
        const auto& ukernel = getuKernelInterface(m);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qsi8d32pscalef32_f16_neon(m_step, K, group_size, mr, kr, sr);
        return ((m + m_step - 1) / m_step) * packedlhs_block_in_bytes;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        auto* lhs = srcMem->getDataAs<float16_t>();
        auto* dst = dstMem->getDataAs<float16_t>();

        auto* lhs_packed = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed = rhsPackedMem->getDataAs<int8_t>();

        const auto& ukernel = getuKernelInterface(M);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t n_step = ukernel.get_n_step();
        const size_t m_blocks = (M + m_step - 1) / m_step;
        const size_t n_blocks = (N + n_step - 1) / n_step;
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qsi8d32pscalef32_f16_neon(m_step, K, group_size, mr, kr, sr);

        const size_t lhs_stride = K * sizeof(float16_t);
        const size_t dst_stride_row = N * sizeof(float16_t);
        const size_t dst_stride_col = sizeof(float16_t);

        ParallelNestingContext nested_context;

        cpu_parallel->parallel_for(m_blocks, [&](size_t m_blk) {
            const size_t m_start = m_blk * m_step;
            const size_t m_iter = std::min(M - m_start, m_step);

            auto* lhs_packed_block = lhs_packed + m_blk * packedlhs_block_in_bytes;

            kai_run_lhs_quant_pack_qsi8d32pscalef32_f16_neon(m_iter,
                                                             K,
                                                             group_size,
                                                             mr,
                                                             kr,
                                                             sr,
                                                             0,
                                                             lhs + m_start * K,
                                                             lhs_stride,
                                                             lhs_packed_block);

            cpu_parallel->parallel_for(n_blocks, [&](size_t n_blk) {
                const size_t n_start = n_blk * n_step;
                const size_t n_iter = std::min(N - n_start, n_step);

                const size_t rhs_packed_offset = ukernel.get_rhs_packed_offset(n_start, K, group_size);
                const size_t dst_offset = ukernel.get_dst_offset(m_start, n_start, dst_stride_row);

                const auto* rhs_ptr = static_cast<const void*>(rhs_packed + rhs_packed_offset);
                auto* dst_ptr = dst + dst_offset / sizeof(float16_t);

                ukernel.run_matmul(m_iter,
                                   n_iter,
                                   K,
                                   group_size,
                                   lhs_packed_block,
                                   rhs_ptr,
                                   dst_ptr,
                                   dst_stride_row,
                                   dst_stride_col,
                                   -65504.0F,
                                   65504.0F);
            });
        });
    }
};

// uKernel specialized for FP32
template <>
class uKernel<KAIKernelTag::F32_NEON_MLA> : public uKernelBase {
private:
    static constexpr kai_matmul_clamp_f32_f32_f32p_ukernel uKernelInterface{
        kai_get_m_step_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_n_step_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_nr_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_kr_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_sr_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_lhs_offset_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_rhs_packed_offset_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_dst_offset_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_get_dst_size_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla,
        kai_run_matmul_clamp_f32_f32_f32p8x1biasf32_6x8x4_neon_mla};

public:
    uKernel(size_t N, size_t K, const MemoryArgs& memory, MemoryPtr& rhsPackedMem, MemoryPtr& lhsPackedMem)
        : uKernelBase(N, K, memory, rhsPackedMem, lhsPackedMem) {}

    size_t getRHSPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_kxn_f32p8x1biasf32_f32_f32_neon(N, K);
    }

    size_t getLHSPackedSize(size_t m) override {
        return 0;
    }

    static std::pair<bool, std::string> supports(const FCConfig& config, [[maybe_unused]] size_t K) {
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_SRC)->getPrecision() == ov::element::f32, "Source must be f32.")
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_WEI)->getPrecision() == ov::element::f32, "Weights must be f32.")
        KAI_KERNEL_SUPPORTS(!hasWeightScales(config), "Float kernel cannot apply weight scales.")

        return std::make_pair(true, " ");
    }

    void packWeights(const MemoryArgs& memory, bool isTransposed) override {
        MemoryCPtr weightsMemory = memory.at(ARG_WEI);
        std::vector<float> biasTemporaryMem, scaleTemporaryMem;
        float* biasPtr = getBiasAsFloat(biasTemporaryMem);

        size_t nr = uKernelInterface.get_nr();
        size_t kr = uKernelInterface.get_kr();
        size_t sr = uKernelInterface.get_sr();

        auto* rhs = static_cast<float*>(weightsMemory->getData());
        // KleidiAI provides only a KxN packer for this kernel; NxK weights are transposed to KxN first.
        std::vector<float> rhsKxN;
        if (!isTransposed) {
            rhsKxN.resize(N * K);
            ov::parallel_for(K, [&](size_t k) {
                for (size_t n = 0; n < N; ++n) {
                    rhsKxN[k * N + n] = rhs[n * K + k];
                }
            });
            rhs = rhsKxN.data();
        }
        const size_t rhs_stride = N * sizeof(float);
        auto* rhs_packed = static_cast<float*>(rhsPackedMem->getData());
        kai_run_rhs_pack_kxn_f32p8x1biasf32_f32_f32_neon(1,
                                                         N,
                                                         K,
                                                         nr,
                                                         kr,
                                                         sr,
                                                         rhs_stride,
                                                         rhs,
                                                         biasPtr,
                                                         nullptr,
                                                         rhs_packed,
                                                         0,
                                                         nullptr);
    }

    [[nodiscard]] KAIKernelTag getKernelTag() const override {
        return KAIKernelTag::F32_NEON_MLA;
    }

    [[nodiscard]] size_t getMStep([[maybe_unused]] size_t m) const override {
        return uKernelInterface.get_m_step();
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        size_t BLOCK_SIZE = uKernelInterface.get_n_step();

        const auto& _ukernel = uKernelInterface;
        size_t n_blocks = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;
        auto* rhs_packed = static_cast<float*>(rhsPackedMem->getData());
        const size_t dst_stride_row = N * sizeof(float);
        auto* dst = dstMem->getDataAs<float>();
        auto* lhs = srcMem->getDataAs<float>();
        const size_t lhs_stride = K * sizeof(float);
        const size_t dst_stride_col = sizeof(float);

        cpu_parallel->parallel_for(n_blocks, [&](size_t n_block) {
            size_t n_start = (n_block * BLOCK_SIZE);
            size_t n_end = std::min(n_start + BLOCK_SIZE, N);
            size_t n_block_size = n_end - n_start;
            const size_t rhs_packed_offset = _ukernel.get_rhs_packed_offset(n_start, K);
            const size_t dst_offset = _ukernel.get_dst_offset(0, n_start, dst_stride_row);
            const float* rhs_ptr = (rhs_packed + rhs_packed_offset / sizeof(float));
            float* dst_ptr = (dst + dst_offset / (sizeof(float)));

            _ukernel.run_matmul(M,
                                n_block_size,
                                K,
                                lhs,
                                lhs_stride,
                                rhs_ptr,
                                dst_ptr,
                                dst_stride_row,
                                dst_stride_col,
                                FLOAT_MIN,
                                FLOAT_MAX);
        });
    }
};

// uKernel specialized for FP16
template <>
class uKernel<KAIKernelTag::F16_NEON_MLA> : public uKernelBase {
private:
    static constexpr kai_matmul_clamp_f16_f16_f16p_ukernel uKernelInterface{
        kai_get_m_step_matmul_clamp_f16_f16_f16p16x1biasf16_6x16x8_neon_mla,
        kai_get_n_step_matmul_clamp_f16_f16_f16p16x1biasf16_6x16x8_neon_mla,
        kai_get_nr_matmul_clamp_f16_f16_f16p16x1biasf16_6x16x8_neon_mla,
        kai_get_kr_matmul_clamp_f16_f16_f16p16x1biasf16_6x16x8_neon_mla,
        kai_get_sr_matmul_clamp_f16_f16_f16p16x1biasf16_6x16x8_neon_mla,
        kai_get_lhs_offset_matmul_clamp_f16_f16_f16p16x1biasf16_6x16x8_neon_mla,
        kai_get_rhs_packed_offset_matmul_clamp_f16_f16_f16p16x1biasf16_6x16x8_neon_mla,
        kai_get_dst_offset_matmul_clamp_f16_f16_f16p16x1biasf16_6x16x8_neon_mla,
        kai_get_dst_size_matmul_clamp_f16_f16_f16p16x1biasf16_6x16x8_neon_mla,
        kai_run_matmul_clamp_f16_f16_f16p16x1biasf16_6x16x8_neon_mla};

public:
    uKernel(size_t N, size_t K, const MemoryArgs& memory, MemoryPtr& rhsPackedMem, MemoryPtr& lhsPackedMem)
        : uKernelBase(N, K, memory, rhsPackedMem, lhsPackedMem) {}

    size_t getRHSPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_kxn_f16p16x1biasf16_f16_f16_neon(N, K);
    }

    size_t getLHSPackedSize([[maybe_unused]] size_t m) override {
        return 0;
    }

    static std::pair<bool, std::string> supports(const FCConfig& config, [[maybe_unused]] size_t K) {
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_SRC)->getPrecision() == ov::element::f16, "Source must be f16.")
        KAI_KERNEL_SUPPORTS(hasHardwareSupport(ov::element::f16), "Requires Arm FP16 arithmetic support.")
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_WEI)->getPrecision() == ov::element::f16, "Weights must be f16.")
        KAI_KERNEL_SUPPORTS(!hasWeightScales(config), "Float kernel cannot apply weight scales.")

        return std::make_pair(true, " ");
    }

    void packWeights(const MemoryArgs& memory, bool isTransposed) override {
        // The packed RHS stores the bias in f16 next to the weights.
        std::vector<float> biasTemporaryMem;
        const float* biasPtr = getBiasAsFloat(biasTemporaryMem);
        const std::vector<float16_t> bias(biasPtr, biasPtr + N);

        const auto* rhs = memory.at(ARG_WEI)->getDataAs<const float16_t>();
        // KleidiAI provides only a KxN packer for this kernel; NxK weights are transposed to KxN first.
        std::vector<float16_t> rhsKxN;
        if (!isTransposed) {
            rhsKxN.resize(N * K);
            ov::parallel_for(K, [&](size_t k) {
                for (size_t n = 0; n < N; ++n) {
                    rhsKxN[k * N + n] = rhs[n * K + k];
                }
            });
            rhs = rhsKxN.data();
        }
        kai_run_rhs_pack_kxn_f16p16x1biasf16_f16_f16_neon(1,
                                                          N,
                                                          K,
                                                          uKernelInterface.get_nr(),
                                                          uKernelInterface.get_kr(),
                                                          uKernelInterface.get_sr(),
                                                          N * sizeof(float16_t),
                                                          rhs,
                                                          bias.data(),
                                                          nullptr,
                                                          rhsPackedMem->getData(),
                                                          0,
                                                          nullptr);
    }

    [[nodiscard]] KAIKernelTag getKernelTag() const override {
        return KAIKernelTag::F16_NEON_MLA;
    }

    [[nodiscard]] size_t getMStep([[maybe_unused]] size_t m) const override {
        return uKernelInterface.get_m_step();
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        const size_t n_step = uKernelInterface.get_n_step();
        const size_t n_blocks = (N + n_step - 1) / n_step;
        const auto* rhs_packed = rhsPackedMem->getDataAs<const uint8_t>();
        const auto* lhs = srcMem->getDataAs<const float16_t>();
        auto* dst = dstMem->getDataAs<float16_t>();
        const size_t lhs_stride = K * sizeof(float16_t);
        const size_t dst_stride_row = N * sizeof(float16_t);
        const size_t dst_stride_col = sizeof(float16_t);

        cpu_parallel->parallel_for(n_blocks, [&](size_t n_block) {
            const size_t n_start = n_block * n_step;
            const size_t n_block_size = std::min(n_step, N - n_start);
            const size_t rhs_packed_offset = uKernelInterface.get_rhs_packed_offset(n_start, K);
            const size_t dst_offset = uKernelInterface.get_dst_offset(0, n_start, dst_stride_row);

            uKernelInterface.run_matmul(M,
                                        n_block_size,
                                        K,
                                        lhs,
                                        lhs_stride,
                                        rhs_packed + rhs_packed_offset,
                                        dst + dst_offset / sizeof(float16_t),
                                        dst_stride_row,
                                        dst_stride_col,
                                        -65504.0F,
                                        65504.0F);
        });
    }
};

template <>
class uKernel<KAIKernelTag::I8_NEON_CHANNEL_SYM_F32> : public uKernelBase {
private:
    size_t nr, kr, sr;
    using uKernelInterfaceType = kai_matmul_clamp_f32_qai8dxp_qsi8cxp_ukernel;

    static constexpr uKernelInterfaceType dotprodInterface{
        kai_get_m_step_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_n_step_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_mr_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_nr_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_run_matmul_clamp_f32_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod};

    static constexpr uKernelInterfaceType i8mmInterface{
        kai_get_m_step_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_n_step_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_run_matmul_clamp_f32_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm};

    static const uKernelInterfaceType& getuKernelInterface(size_t M) {
        return (M > 1 && hasArmISASupport(ArmISA::I8MM)) ? i8mmInterface : dotprodInterface;
    }

public:
    uKernel(size_t N, size_t K, const MemoryArgs& memory, MemoryPtr& rhsPackedMem, MemoryPtr& lhsPackedMem)
        : uKernelBase(N, K, memory, rhsPackedMem, lhsPackedMem) {
        OPENVINO_ASSERT(dotprodInterface.get_nr() == i8mmInterface.get_nr());
        nr = dotprodInterface.get_nr();
        OPENVINO_ASSERT(dotprodInterface.get_kr() == i8mmInterface.get_kr());
        kr = dotprodInterface.get_kr();
        OPENVINO_ASSERT(dotprodInterface.get_sr() == i8mmInterface.get_sr());
        sr = dotprodInterface.get_sr();
    }

    size_t getRHSPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_kxn_qsi8cxp_qsi8cx_neon(N, K, nr, kr, sr);
    }

    static std::pair<bool, std::string> supports(const FCConfig& config, [[maybe_unused]] size_t K) {
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_SRC)->getPrecision() == ov::element::f32, "Source must be f32.")
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_WEI)->getPrecision() == ov::element::i8, "Weights must be i8.")
        const auto scalesIt = config.descs.find(ARG_WEI | ARG_ATTR_SCALES);
        KAI_KERNEL_SUPPORTS(scalesIt != config.descs.end() && scalesIt->second != nullptr && !scalesIt->second->empty(),
                            "Quantized weights require scales.")
        KAI_KERNEL_SUPPORTS(!isGroupQuantizationEnabled(config),
                            "Per-channel kernel does not support group quantization.")
        KAI_KERNEL_SUPPORTS(!isAsymmetricQuantizationEnabled(config),
                            "Per-channel kernel supports symmetric quantization only.")

        return std::make_pair(true, " ");
    }

    void packWeights(const MemoryArgs& memory, bool isTransposed) override {
        MemoryCPtr weightsMemory = memory.at(ARG_WEI);
        std::vector<float> biasTemporaryMem, scaleTemporaryMem;
        float* biasPtr = getBiasAsFloat(biasTemporaryMem);
        float* scalePtr = getScalesAsFloat(scaleTemporaryMem, isTransposed);

        auto* rhs_native_qs8cx = weightsMemory->getDataAs<int8_t>();
        auto* rhs_packed_qs8cx = static_cast<int8_t*>(rhsPackedMem->getData());
        kai_rhs_pack_qsi8cx_params params{};
        params.lhs_zero_point = 1;
        // Both packers produce the same packed layout: NxK weights by default, KxN when isTransposed.
        const auto runRhsPack =
            isTransposed ? kai_run_rhs_pack_kxn_qsi8cxp_qsi8cx_neon : kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon;
        runRhsPack(1, N, K, nr, kr, sr, rhs_native_qs8cx, biasPtr, scalePtr, rhs_packed_qs8cx, 0, &params);
    }

    [[nodiscard]] KAIKernelTag getKernelTag() const override {
        return KAIKernelTag::I8_NEON_CHANNEL_SYM_F32;
    }

    [[nodiscard]] size_t getMStep(size_t m) const override {
        return getuKernelInterface(m).get_m_step();
    }

    size_t getLHSPackedSize(size_t m) override {
        const auto& ukernel = getuKernelInterface(m);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        // One full-size packed block per m_step rows; the last block may be partially filled
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(m_step, K, mr, kr, sr);
        return ((m + m_step - 1) / m_step) * packedlhs_block_in_bytes;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        auto* lhs = srcMem->getDataAs<float>();
        auto* dst = dstMem->getDataAs<float>();

        auto* lhs_packed = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed = rhsPackedMem->getDataAs<int8_t>();

        // GEMM kernel when M > 1, GEMV kernel otherwise; the same kernel processes every M block
        const auto& ukernel = getuKernelInterface(M);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t n_step = ukernel.get_n_step();
        const size_t m_blocks = (M + m_step - 1) / m_step;
        const size_t n_blocks = (N + n_step - 1) / n_step;
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(m_step, K, mr, kr, sr);

        const size_t lhs_stride = K * sizeof(float);
        const size_t dst_stride_row = N * sizeof(float);
        const size_t dst_stride_col = sizeof(float);

        ParallelNestingContext nested_context;

        cpu_parallel->parallel_for(m_blocks, [&](size_t m_blk) {
            const size_t m_start = m_blk * m_step;
            const size_t m_iter = std::min(M - m_start, m_step);

            auto* lhs_packed_block = lhs_packed + m_blk * packedlhs_block_in_bytes;

            kai_run_lhs_quant_pack_qai8dxp_f32(m_iter,
                                               K,
                                               mr,
                                               kr,
                                               sr,
                                               0,
                                               lhs + m_start * K,
                                               lhs_stride,
                                               lhs_packed_block);

            cpu_parallel->parallel_for(n_blocks, [&](size_t n_blk) {
                const size_t n_start = n_blk * n_step;
                const size_t n_iter = std::min(N - n_start, n_step);

                const size_t rhs_packed_offset = ukernel.get_rhs_packed_offset(n_start, K);
                const size_t dst_offset = ukernel.get_dst_offset(m_start, n_start, dst_stride_row);

                const auto* rhs_ptr = static_cast<const void*>(rhs_packed + rhs_packed_offset);
                auto* dst_ptr = dst + dst_offset / sizeof(float);

                ukernel.run_matmul(m_iter,
                                   n_iter,
                                   K,
                                   lhs_packed_block,
                                   rhs_ptr,
                                   dst_ptr,
                                   dst_stride_row,
                                   dst_stride_col,
                                   FLOAT_MIN,
                                   FLOAT_MAX);
            });
        });
    }
};

template <>
class uKernel<KAIKernelTag::I8_NEON_CHANNEL_SYM_F16> : public uKernelBase {
private:
    size_t nr, kr, sr;
    using uKernelInterfaceType = kai_matmul_clamp_f16_qai8dxp_qsi8cxp_ukernel;

    static constexpr uKernelInterfaceType dotprodInterface{
        kai_get_m_step_matmul_clamp_f16_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_n_step_matmul_clamp_f16_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_mr_matmul_clamp_f16_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_nr_matmul_clamp_f16_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_kr_matmul_clamp_f16_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_sr_matmul_clamp_f16_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f16_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f16_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f16_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f16_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod,
        kai_run_matmul_clamp_f16_qai8dxp1x8_qsi8cxp4x8_1x4_neon_dotprod};

    static constexpr uKernelInterfaceType i8mmInterface{
        kai_get_m_step_matmul_clamp_f16_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_n_step_matmul_clamp_f16_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_mr_matmul_clamp_f16_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_nr_matmul_clamp_f16_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_kr_matmul_clamp_f16_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_sr_matmul_clamp_f16_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_lhs_packed_offset_matmul_clamp_f16_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_rhs_packed_offset_matmul_clamp_f16_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_dst_offset_matmul_clamp_f16_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_get_dst_size_matmul_clamp_f16_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm,
        kai_run_matmul_clamp_f16_qai8dxp4x8_qsi8cxp4x8_16x4_neon_i8mm};

    static const uKernelInterfaceType& getuKernelInterface(size_t M) {
        return (M > 1 && hasArmISASupport(ArmISA::I8MM)) ? i8mmInterface : dotprodInterface;
    }

public:
    uKernel(size_t N, size_t K, const MemoryArgs& memory, MemoryPtr& rhsPackedMem, MemoryPtr& lhsPackedMem)
        : uKernelBase(N, K, memory, rhsPackedMem, lhsPackedMem) {
        OPENVINO_ASSERT(dotprodInterface.get_nr() == i8mmInterface.get_nr());
        nr = dotprodInterface.get_nr();
        OPENVINO_ASSERT(dotprodInterface.get_kr() == i8mmInterface.get_kr());
        kr = dotprodInterface.get_kr();
        OPENVINO_ASSERT(dotprodInterface.get_sr() == i8mmInterface.get_sr());
        sr = dotprodInterface.get_sr();
    }

    size_t getRHSPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_kxn_qsi8cxp_qsi8cx_neon(N, K, nr, kr, sr);
    }

    static std::pair<bool, std::string> supports(const FCConfig& config, [[maybe_unused]] size_t K) {
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_SRC)->getPrecision() == ov::element::f16, "Source must be f16.")
        KAI_KERNEL_SUPPORTS(hasHardwareSupport(ov::element::f16), "Requires Arm FP16 arithmetic support.")
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_WEI)->getPrecision() == ov::element::i8, "Weights must be i8.")
        KAI_KERNEL_SUPPORTS(hasWeightScales(config), "Quantized weights require scales.")
        KAI_KERNEL_SUPPORTS(!isGroupQuantizationEnabled(config),
                            "Per-channel kernel does not support group quantization.")
        KAI_KERNEL_SUPPORTS(!isAsymmetricQuantizationEnabled(config),
                            "Per-channel kernel supports symmetric quantization only.")

        return std::make_pair(true, " ");
    }

    void packWeights(const MemoryArgs& memory, bool isTransposed) override {
        MemoryCPtr weightsMemory = memory.at(ARG_WEI);
        std::vector<float> biasTemporaryMem, scaleTemporaryMem;
        float* biasPtr = getBiasAsFloat(biasTemporaryMem);
        float* scalePtr = getScalesAsFloat(scaleTemporaryMem, isTransposed);

        auto* rhs_native_qs8cx = weightsMemory->getDataAs<int8_t>();
        auto* rhs_packed_qs8cx = static_cast<int8_t*>(rhsPackedMem->getData());
        kai_rhs_pack_qsi8cx_params params{};
        params.lhs_zero_point = 1;
        // Both packers produce the same packed layout: NxK weights by default, KxN when isTransposed.
        const auto runRhsPack =
            isTransposed ? kai_run_rhs_pack_kxn_qsi8cxp_qsi8cx_neon : kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon;
        runRhsPack(1, N, K, nr, kr, sr, rhs_native_qs8cx, biasPtr, scalePtr, rhs_packed_qs8cx, 0, &params);
    }

    [[nodiscard]] KAIKernelTag getKernelTag() const override {
        return KAIKernelTag::I8_NEON_CHANNEL_SYM_F16;
    }

    [[nodiscard]] size_t getMStep(size_t m) const override {
        return getuKernelInterface(m).get_m_step();
    }

    size_t getLHSPackedSize(size_t m) override {
        const auto& ukernel = getuKernelInterface(m);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        // One full-size packed block per m_step rows; the last block may be partially filled
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f16_neon(m_step, K, mr, kr, sr);
        return ((m + m_step - 1) / m_step) * packedlhs_block_in_bytes;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        auto* lhs = srcMem->getDataAs<float16_t>();
        auto* dst = dstMem->getDataAs<float16_t>();

        auto* lhs_packed = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed = rhsPackedMem->getDataAs<int8_t>();

        // GEMM kernel when M > 1, GEMV kernel otherwise; the same kernel processes every M block
        const auto& ukernel = getuKernelInterface(M);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t n_step = ukernel.get_n_step();
        const size_t m_blocks = (M + m_step - 1) / m_step;
        const size_t n_blocks = (N + n_step - 1) / n_step;
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f16_neon(m_step, K, mr, kr, sr);

        const size_t lhs_stride = K * sizeof(float16_t);
        const size_t dst_stride_row = N * sizeof(float16_t);
        const size_t dst_stride_col = sizeof(float16_t);

        ParallelNestingContext nested_context;

        cpu_parallel->parallel_for(m_blocks, [&](size_t m_blk) {
            const size_t m_start = m_blk * m_step;
            const size_t m_iter = std::min(M - m_start, m_step);

            auto* lhs_packed_block = lhs_packed + m_blk * packedlhs_block_in_bytes;

            // Pack one row at a time: KleidiAI's 4-row path (mr == 4) truncates instead of rounding to nearest,
            // which biases the quantized activations.
            for (size_t m = 0; m < m_iter; ++m) {
                const size_t row = m_start + m;
                auto* lhs_packed_row =
                    lhs_packed_block + kai_get_lhs_packed_offset_lhs_quant_pack_qai8dxp_f16_neon(m, K, mr, kr, sr);
                kai_run_lhs_quant_pack_qai8dxp_f16_neon(1, K, mr, kr, sr, m, lhs + row * K, lhs_stride, lhs_packed_row);
            }

            cpu_parallel->parallel_for(n_blocks, [&](size_t n_blk) {
                const size_t n_start = n_blk * n_step;
                const size_t n_iter = std::min(N - n_start, n_step);

                const size_t rhs_packed_offset = ukernel.get_rhs_packed_offset(n_start, K);
                const size_t dst_offset = ukernel.get_dst_offset(m_start, n_start, dst_stride_row);

                const auto* rhs_ptr = static_cast<const void*>(rhs_packed + rhs_packed_offset);
                auto* dst_ptr = dst + dst_offset / sizeof(float16_t);

                ukernel.run_matmul(m_iter,
                                   n_iter,
                                   K,
                                   lhs_packed_block,
                                   rhs_ptr,
                                   dst_ptr,
                                   dst_stride_row,
                                   dst_stride_col,
                                   -65504.0F,
                                   65504.0F);
            });
        });
    }
};

template <>
class uKernel<KAIKernelTag::I4_NEON_CHANNEL_SYM_F32> : public uKernelBase {
private:
    size_t nr, kr, sr;
    using uKernelInterfaceType = kai_matmul_clamp_f32_qai8dxp_qsi4cxp_ukernel;

    static constexpr uKernelInterfaceType dotprodInterface{
        kai_get_m_step_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_n_step_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_mr_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_nr_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod,
        kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4cxp8x8_1x8x32_neon_dotprod};

    static constexpr uKernelInterfaceType i8mmInterface{
        kai_get_m_step_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_n_step_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm,
        kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4cxp8x8_8x8x32_neon_i8mm};

    static const uKernelInterfaceType& getuKernelInterface(size_t M) {
        return (M > 1 && hasArmISASupport(ArmISA::I8MM)) ? i8mmInterface : dotprodInterface;
    }

public:
    uKernel(size_t N, size_t K, const MemoryArgs& memory, MemoryPtr& rhsPackedMem, MemoryPtr& lhsPackedMem)
        : uKernelBase(N, K, memory, rhsPackedMem, lhsPackedMem) {
        OPENVINO_ASSERT(dotprodInterface.get_nr() == i8mmInterface.get_nr());
        nr = dotprodInterface.get_nr();
        OPENVINO_ASSERT(dotprodInterface.get_kr() == i8mmInterface.get_kr());
        kr = dotprodInterface.get_kr();
        OPENVINO_ASSERT(dotprodInterface.get_sr() == i8mmInterface.get_sr());
        sr = dotprodInterface.get_sr();
    }

    size_t getRHSPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_nxk_qsi4cxp_qs4cxs1s0(N, K, nr, kr, sr);
    }

    static std::pair<bool, std::string> supports(const FCConfig& config, [[maybe_unused]] size_t K) {
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_SRC)->getPrecision() == ov::element::f32, "Source must be f32.")
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_WEI)->getPrecision() == ov::element::i4, "Weights must be i4.")
        const auto scalesIt = config.descs.find(ARG_WEI | ARG_ATTR_SCALES);
        KAI_KERNEL_SUPPORTS(scalesIt != config.descs.end() && scalesIt->second != nullptr && !scalesIt->second->empty(),
                            "Quantized weights require scales.")
        KAI_KERNEL_SUPPORTS(!isGroupQuantizationEnabled(config),
                            "Per-channel kernel does not support group quantization.")
        KAI_KERNEL_SUPPORTS(!isAsymmetricQuantizationEnabled(config),
                            "Per-channel kernel supports symmetric quantization only.")

        return std::make_pair(true, " ");
    }

    void packWeights(const MemoryArgs& memory, bool isTransposed) override {
        MemoryCPtr weightsMemory = memory.at(ARG_WEI);
        std::vector<float> biasTemporaryMem, scaleTemporaryMem;
        float* biasPtr = getBiasAsFloat(biasTemporaryMem);
        float* scalePtr = getScalesAsFloat(scaleTemporaryMem, isTransposed);

        kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0_params params{};
        params.lhs_zero_point = 1;
        params.rhs_zero_point = 0;
        auto* rhs_native_qs4cx = weightsMemory->getDataAs<uint8_t>();
        auto* rhs_packed_qs4cx = static_cast<int8_t*>(rhsPackedMem->getData());

        if (isTransposed) {
            kai_run_rhs_pack_kxn_qsi4cxp_qs4cxs1s0(1,
                                                   N,
                                                   K,
                                                   nr,
                                                   kr,
                                                   sr,
                                                   rhs_native_qs4cx,
                                                   biasPtr,
                                                   scalePtr,
                                                   rhs_packed_qs4cx,
                                                   0,
                                                   &params);
        } else {
            kai_run_rhs_pack_nxk_qsi4cxp_qs4cxs1s0(1,
                                                   N,
                                                   K,
                                                   nr,
                                                   kr,
                                                   sr,
                                                   rhs_native_qs4cx,
                                                   biasPtr,
                                                   scalePtr,
                                                   rhs_packed_qs4cx,
                                                   0,
                                                   &params);
        }
    }

    [[nodiscard]] KAIKernelTag getKernelTag() const override {
        return KAIKernelTag::I4_NEON_CHANNEL_SYM_F32;
    }

    [[nodiscard]] size_t getMStep(size_t m) const override {
        return getuKernelInterface(m).get_m_step();
    }

    size_t getLHSPackedSize(size_t m) override {
        const auto& ukernel = getuKernelInterface(m);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(m_step, K, mr, kr, sr);
        return ((m + m_step - 1) / m_step) * packedlhs_block_in_bytes;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        auto* lhs = srcMem->getDataAs<float>();
        auto* dst = dstMem->getDataAs<float>();

        auto* lhs_packed = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed = rhsPackedMem->getDataAs<int8_t>();

        // GEMM kernel when M > 1, GEMV kernel otherwise; the same kernel processes every M block
        const auto& ukernel = getuKernelInterface(M);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t n_step = ukernel.get_n_step();
        const size_t m_blocks = (M + m_step - 1) / m_step;
        const size_t n_blocks = (N + n_step - 1) / n_step;
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(m_step, K, mr, kr, sr);

        const size_t lhs_stride = K * sizeof(float);
        const size_t dst_stride_row = N * sizeof(float);
        const size_t dst_stride_col = sizeof(float);

        ParallelNestingContext nested_context;

        cpu_parallel->parallel_for(m_blocks, [&](size_t m_blk) {
            const size_t m_start = m_blk * m_step;
            const size_t m_iter = std::min(M - m_start, m_step);

            auto* lhs_packed_block = lhs_packed + m_blk * packedlhs_block_in_bytes;

            kai_run_lhs_quant_pack_qai8dxp_f32(m_iter,
                                               K,
                                               mr,
                                               kr,
                                               sr,
                                               0,
                                               lhs + m_start * K,
                                               lhs_stride,
                                               lhs_packed_block);

            cpu_parallel->parallel_for(n_blocks, [&](size_t n_blk) {
                const size_t n_start = n_blk * n_step;
                const size_t n_iter = std::min(N - n_start, n_step);

                const size_t rhs_packed_offset = ukernel.get_rhs_packed_offset(n_start, K);
                const size_t dst_offset = ukernel.get_dst_offset(m_start, n_start, dst_stride_row);

                const auto* rhs_ptr = static_cast<const void*>(rhs_packed + rhs_packed_offset);
                auto* dst_ptr = dst + dst_offset / sizeof(float);

                ukernel.run_matmul(m_iter,
                                   n_iter,
                                   K,
                                   lhs_packed_block,
                                   rhs_ptr,
                                   dst_ptr,
                                   dst_stride_row,
                                   dst_stride_col,
                                   FLOAT_MIN,
                                   FLOAT_MAX);
            });
        });
    }
};

template <>
class uKernel<KAIKernelTag::I4_NEON_CHANNEL_SYM_F16> : public uKernelBase {
private:
    size_t nr, kr, sr;
    using uKernelInterfaceType = kai_matmul_clamp_f16_qai8dxp_qsi4cxp_ukernel;

    static constexpr uKernelInterfaceType dotprodInterface{
        kai_get_m_step_matmul_clamp_f16_qai8dxp1x8_qsi4cxp4x8_1x4_neon_dotprod,
        kai_get_n_step_matmul_clamp_f16_qai8dxp1x8_qsi4cxp4x8_1x4_neon_dotprod,
        kai_get_mr_matmul_clamp_f16_qai8dxp1x8_qsi4cxp4x8_1x4_neon_dotprod,
        kai_get_nr_matmul_clamp_f16_qai8dxp1x8_qsi4cxp4x8_1x4_neon_dotprod,
        kai_get_kr_matmul_clamp_f16_qai8dxp1x8_qsi4cxp4x8_1x4_neon_dotprod,
        kai_get_sr_matmul_clamp_f16_qai8dxp1x8_qsi4cxp4x8_1x4_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f16_qai8dxp1x8_qsi4cxp4x8_1x4_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f16_qai8dxp1x8_qsi4cxp4x8_1x4_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f16_qai8dxp1x8_qsi4cxp4x8_1x4_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f16_qai8dxp1x8_qsi4cxp4x8_1x4_neon_dotprod,
        kai_run_matmul_clamp_f16_qai8dxp1x8_qsi4cxp4x8_1x4_neon_dotprod};

    static constexpr uKernelInterfaceType i8mmInterface{
        kai_get_m_step_matmul_clamp_f16_qai8dxp4x8_qsi4cxp4x8_16x4_neon_i8mm,
        kai_get_n_step_matmul_clamp_f16_qai8dxp4x8_qsi4cxp4x8_16x4_neon_i8mm,
        kai_get_mr_matmul_clamp_f16_qai8dxp4x8_qsi4cxp4x8_16x4_neon_i8mm,
        kai_get_nr_matmul_clamp_f16_qai8dxp4x8_qsi4cxp4x8_16x4_neon_i8mm,
        kai_get_kr_matmul_clamp_f16_qai8dxp4x8_qsi4cxp4x8_16x4_neon_i8mm,
        kai_get_sr_matmul_clamp_f16_qai8dxp4x8_qsi4cxp4x8_16x4_neon_i8mm,
        kai_get_lhs_packed_offset_matmul_clamp_f16_qai8dxp4x8_qsi4cxp4x8_16x4_neon_i8mm,
        kai_get_rhs_packed_offset_matmul_clamp_f16_qai8dxp4x8_qsi4cxp4x8_16x4_neon_i8mm,
        kai_get_dst_offset_matmul_clamp_f16_qai8dxp4x8_qsi4cxp4x8_16x4_neon_i8mm,
        kai_get_dst_size_matmul_clamp_f16_qai8dxp4x8_qsi4cxp4x8_16x4_neon_i8mm,
        kai_run_matmul_clamp_f16_qai8dxp4x8_qsi4cxp4x8_16x4_neon_i8mm};

    static const uKernelInterfaceType& getuKernelInterface(size_t M) {
        return (M > 1 && hasArmISASupport(ArmISA::I8MM)) ? i8mmInterface : dotprodInterface;
    }

public:
    uKernel(size_t N, size_t K, const MemoryArgs& memory, MemoryPtr& rhsPackedMem, MemoryPtr& lhsPackedMem)
        : uKernelBase(N, K, memory, rhsPackedMem, lhsPackedMem) {
        OPENVINO_ASSERT(dotprodInterface.get_nr() == i8mmInterface.get_nr());
        nr = dotprodInterface.get_nr();
        OPENVINO_ASSERT(dotprodInterface.get_kr() == i8mmInterface.get_kr());
        kr = dotprodInterface.get_kr();
        OPENVINO_ASSERT(dotprodInterface.get_sr() == i8mmInterface.get_sr());
        sr = dotprodInterface.get_sr();
    }

    size_t getRHSPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_nxk_qsi4cxp_qs4cxs1s0(N, K, nr, kr, sr);
    }

    static std::pair<bool, std::string> supports(const FCConfig& config, [[maybe_unused]] size_t K) {
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_SRC)->getPrecision() == ov::element::f16, "Source must be f16.")
        KAI_KERNEL_SUPPORTS(hasHardwareSupport(ov::element::f16), "Requires Arm FP16 arithmetic support.")
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_WEI)->getPrecision() == ov::element::i4, "Weights must be i4.")
        KAI_KERNEL_SUPPORTS(hasWeightScales(config), "Quantized weights require scales.")
        KAI_KERNEL_SUPPORTS(!isGroupQuantizationEnabled(config),
                            "Per-channel kernel does not support group quantization.")
        KAI_KERNEL_SUPPORTS(!isAsymmetricQuantizationEnabled(config),
                            "Per-channel kernel supports symmetric quantization only.")

        return std::make_pair(true, " ");
    }

    void packWeights(const MemoryArgs& memory, bool isTransposed) override {
        MemoryCPtr weightsMemory = memory.at(ARG_WEI);
        std::vector<float> biasTemporaryMem, scaleTemporaryMem;
        float* biasPtr = getBiasAsFloat(biasTemporaryMem);
        float* scalePtr = getScalesAsFloat(scaleTemporaryMem, isTransposed);

        kai_rhs_pack_nxk_qsi4cxp_qs4cxs1s0_params params{};
        params.lhs_zero_point = 1;
        params.rhs_zero_point = 0;
        auto* rhs_native_qs4cx = weightsMemory->getDataAs<uint8_t>();
        auto* rhs_packed_qs4cx = static_cast<int8_t*>(rhsPackedMem->getData());

        if (isTransposed) {
            kai_run_rhs_pack_kxn_qsi4cxp_qs4cxs1s0(1,
                                                   N,
                                                   K,
                                                   nr,
                                                   kr,
                                                   sr,
                                                   rhs_native_qs4cx,
                                                   biasPtr,
                                                   scalePtr,
                                                   rhs_packed_qs4cx,
                                                   0,
                                                   &params);
        } else {
            kai_run_rhs_pack_nxk_qsi4cxp_qs4cxs1s0(1,
                                                   N,
                                                   K,
                                                   nr,
                                                   kr,
                                                   sr,
                                                   rhs_native_qs4cx,
                                                   biasPtr,
                                                   scalePtr,
                                                   rhs_packed_qs4cx,
                                                   0,
                                                   &params);
        }
    }

    [[nodiscard]] KAIKernelTag getKernelTag() const override {
        return KAIKernelTag::I4_NEON_CHANNEL_SYM_F16;
    }

    [[nodiscard]] size_t getMStep(size_t m) const override {
        return getuKernelInterface(m).get_m_step();
    }

    size_t getLHSPackedSize(size_t m) override {
        const auto& ukernel = getuKernelInterface(m);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f16_neon(m_step, K, mr, kr, sr);
        return ((m + m_step - 1) / m_step) * packedlhs_block_in_bytes;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        auto* lhs = srcMem->getDataAs<float16_t>();
        auto* dst = dstMem->getDataAs<float16_t>();

        auto* lhs_packed = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed = rhsPackedMem->getDataAs<int8_t>();

        // GEMM kernel when M > 1, GEMV kernel otherwise; the same kernel processes every M block
        const auto& ukernel = getuKernelInterface(M);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t n_step = ukernel.get_n_step();
        const size_t m_blocks = (M + m_step - 1) / m_step;
        const size_t n_blocks = (N + n_step - 1) / n_step;
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f16_neon(m_step, K, mr, kr, sr);

        const size_t lhs_stride = K * sizeof(float16_t);
        const size_t dst_stride_row = N * sizeof(float16_t);
        const size_t dst_stride_col = sizeof(float16_t);

        ParallelNestingContext nested_context;

        cpu_parallel->parallel_for(m_blocks, [&](size_t m_blk) {
            const size_t m_start = m_blk * m_step;
            const size_t m_iter = std::min(M - m_start, m_step);

            auto* lhs_packed_block = lhs_packed + m_blk * packedlhs_block_in_bytes;

            // Pack one row at a time: KleidiAI's 4-row path (mr == 4) truncates instead of rounding to nearest,
            // which biases the quantized activations.
            for (size_t m = 0; m < m_iter; ++m) {
                const size_t row = m_start + m;
                auto* lhs_packed_row =
                    lhs_packed_block + kai_get_lhs_packed_offset_lhs_quant_pack_qai8dxp_f16_neon(m, K, mr, kr, sr);
                kai_run_lhs_quant_pack_qai8dxp_f16_neon(1, K, mr, kr, sr, m, lhs + row * K, lhs_stride, lhs_packed_row);
            }

            cpu_parallel->parallel_for(n_blocks, [&](size_t n_blk) {
                const size_t n_start = n_blk * n_step;
                const size_t n_iter = std::min(N - n_start, n_step);

                const size_t rhs_packed_offset = ukernel.get_rhs_packed_offset(n_start, K);
                const size_t dst_offset = ukernel.get_dst_offset(m_start, n_start, dst_stride_row);

                const auto* rhs_ptr = static_cast<const void*>(rhs_packed + rhs_packed_offset);
                auto* dst_ptr = dst + dst_offset / sizeof(float16_t);

                ukernel.run_matmul(m_iter,
                                   n_iter,
                                   K,
                                   lhs_packed_block,
                                   rhs_ptr,
                                   dst_ptr,
                                   dst_stride_row,
                                   dst_stride_col,
                                   -65504.0F,
                                   65504.0F);
            });
        });
    }
};

template <>
class uKernel<KAIKernelTag::I4_NEON_GROUP_SYM_F32> : public uKernelBase {
private:
    size_t nr, kr, sr;
    using uKernelInterfaceType = kai_matmul_clamp_f32_qai8dxp_qsi4c32p_ukernel;

    static constexpr uKernelInterfaceType dotprodInterface{
        kai_get_m_step_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod,
        kai_get_n_step_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod,
        kai_get_mr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod,
        kai_get_nr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod,
        kai_get_kr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod,
        kai_get_sr_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod,
        kai_run_matmul_clamp_f32_qai8dxp1x8_qsi4c32p8x8_1x8x32_neon_dotprod};

    static constexpr uKernelInterfaceType i8mmInterface{
        kai_get_m_step_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_n_step_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_mr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_nr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_kr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_sr_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_dst_offset_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_get_dst_size_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm,
        kai_run_matmul_clamp_f32_qai8dxp4x8_qsi4c32p8x8_4x8x32_neon_i8mm};

    size_t group_size;

    static const uKernelInterfaceType& getuKernelInterface(size_t M) {
        return (M > 1 && hasArmISASupport(ArmISA::I8MM)) ? i8mmInterface : dotprodInterface;
    }

public:
    uKernel(size_t N, size_t K, const MemoryArgs& memory, MemoryPtr& rhsPackedMem, MemoryPtr& lhsPackedMem)
        : uKernelBase(N, K, memory, rhsPackedMem, lhsPackedMem) {
        OPENVINO_ASSERT(dotprodInterface.get_nr() == i8mmInterface.get_nr());
        nr = dotprodInterface.get_nr();
        OPENVINO_ASSERT(dotprodInterface.get_kr() == i8mmInterface.get_kr());
        kr = dotprodInterface.get_kr();
        OPENVINO_ASSERT(dotprodInterface.get_sr() == i8mmInterface.get_sr());
        sr = dotprodInterface.get_sr();

        const auto scalesDims = memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDesc().getShape().getDims();
        this->group_size = K / scalesDims[1];
    }

    size_t getRHSPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(N, K, nr, kr, sr, group_size, kai_dt_bf16);
    }

    static std::pair<bool, std::string> supports(const FCConfig& config, size_t K) {
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_SRC)->getPrecision() == ov::element::f32, "Source must be f32.")
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_WEI)->getPrecision() == ov::element::i4, "Weights must be i4.")
        const auto scalesIt = config.descs.find(ARG_WEI | ARG_ATTR_SCALES);
        KAI_KERNEL_SUPPORTS(scalesIt != config.descs.end() && scalesIt->second != nullptr && !scalesIt->second->empty(),
                            "Quantized weights require scales.")
        KAI_KERNEL_SUPPORTS(isGroupQuantizationEnabled(config), "Group kernel requires group quantization.")
        const auto scalesDims = scalesIt->second->getShape().getDims();
        KAI_KERNEL_SUPPORTS(K % scalesDims[1] == 0, "Invalid scales shape for group quantization.")
        const auto gs = K / scalesDims[1];
        KAI_KERNEL_SUPPORTS(gs % 32 == 0, "Group size must be a multiple of 32. Got " + std::to_string(gs) + ".")
        KAI_KERNEL_SUPPORTS(!isAsymmetricQuantizationEnabled(config),
                            "Symmetric group kernel does not support zero-points.")

        return std::make_pair(true, " ");
    }

    void packWeights(const MemoryArgs& memory, bool isTransposed) override {
        MemoryCPtr weightsMemory = memory.at(ARG_WEI);
        std::vector<float> biasTemporaryMem, scaleTemporaryMem;
        float* biasPtr = getBiasAsFloat(biasTemporaryMem);
        float* scalePtr = getScalesAsFloat(scaleTemporaryMem, isTransposed);

        auto* rhs_native_qs4cx = weightsMemory->getDataAs<uint8_t>();
        auto scale_stride = (K / group_size) * sizeof(uint16_t);
        auto* rhs_packed = rhsPackedMem->getData();

        const size_t weightBytes = N * K / 2;
        std::vector<uint8_t> convertedRhs(weightBytes);
        for (size_t i = 0; i < weightBytes; i++) {
            convertedRhs[i] = rhs_native_qs4cx[i] ^ 0x88U;
        }

        const size_t numScales = N * (K / group_size);
        std::vector<uint16_t> scalesBf16(numScales);
        for (size_t i = 0; i < numScales; i++) {
            scalesBf16[i] = ov::bfloat16(scalePtr[i]).to_bits();
        }

        if (isTransposed) {
            kai_rhs_pack_kxn_qsi4c32p_qsu4c32s1s0_params params_kxn{};
            params_kxn.lhs_zero_point = 1;
            params_kxn.rhs_zero_point = 8;
            params_kxn.scale_dt = kai_dt_bf16;

            kai_run_rhs_pack_kxn_qsi4c32p_qsu4c32s1s0(1,
                                                      N,
                                                      K,
                                                      nr,
                                                      kr,
                                                      sr,
                                                      group_size,
                                                      convertedRhs.data(),
                                                      N / 2,
                                                      biasPtr,
                                                      scalesBf16.data(),
                                                      scale_stride,
                                                      rhs_packed,
                                                      0,
                                                      &params_kxn);
        } else {
            kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0_params params_nxk{};
            params_nxk.lhs_zero_point = 1;
            params_nxk.rhs_zero_point = 8;
            params_nxk.scale_dt = kai_dt_bf16;
            kai_run_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0(1,
                                                      N,
                                                      K,
                                                      nr,
                                                      kr,
                                                      sr,
                                                      group_size,
                                                      convertedRhs.data(),
                                                      K / 2,
                                                      biasPtr,
                                                      scalesBf16.data(),
                                                      scale_stride,
                                                      rhs_packed,
                                                      0,
                                                      &params_nxk);
        }
    }

    [[nodiscard]] KAIKernelTag getKernelTag() const override {
        return KAIKernelTag::I4_NEON_GROUP_SYM_F32;
    }

    [[nodiscard]] size_t getMStep(size_t m) const override {
        return getuKernelInterface(m).get_m_step();
    }

    size_t getLHSPackedSize(size_t m) override {
        const auto& ukernel = getuKernelInterface(m);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(m_step, K, mr, kr, sr);
        return ((m + m_step - 1) / m_step) * packedlhs_block_in_bytes;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        auto* lhs = srcMem->getDataAs<float>();
        auto* dst = dstMem->getDataAs<float>();

        auto* lhs_packed = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed = rhsPackedMem->getDataAs<int8_t>();

        // GEMM kernel when M > 1, GEMV kernel otherwise; the same kernel processes every M block
        const auto& ukernel = getuKernelInterface(M);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t n_step = ukernel.get_n_step();
        const size_t m_blocks = (M + m_step - 1) / m_step;
        const size_t n_blocks = (N + n_step - 1) / n_step;
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(m_step, K, mr, kr, sr);

        const size_t lhs_stride = K * sizeof(float);
        const size_t dst_stride_row = N * sizeof(float);
        const size_t dst_stride_col = sizeof(float);

        ParallelNestingContext nested_context;

        cpu_parallel->parallel_for(m_blocks, [&](size_t m_blk) {
            const size_t m_start = m_blk * m_step;
            const size_t m_iter = std::min(M - m_start, m_step);

            auto* lhs_packed_block = lhs_packed + m_blk * packedlhs_block_in_bytes;

            kai_run_lhs_quant_pack_qai8dxp_f32(m_iter,
                                               K,
                                               mr,
                                               kr,
                                               sr,
                                               0,
                                               lhs + m_start * K,
                                               lhs_stride,
                                               lhs_packed_block);

            cpu_parallel->parallel_for(n_blocks, [&](size_t n_blk) {
                const size_t n_start = n_blk * n_step;
                const size_t n_iter = std::min(N - n_start, n_step);

                const size_t rhs_packed_offset = ukernel.get_rhs_packed_offset(n_start, K, group_size);
                const size_t dst_offset = ukernel.get_dst_offset(m_start, n_start, dst_stride_row);

                const auto* rhs_ptr = static_cast<const void*>(rhs_packed + rhs_packed_offset);
                auto* dst_ptr = dst + dst_offset / sizeof(float);

                ukernel.run_matmul(m_iter,
                                   n_iter,
                                   K,
                                   group_size,
                                   lhs_packed_block,
                                   rhs_ptr,
                                   dst_ptr,
                                   dst_stride_row,
                                   dst_stride_col,
                                   FLOAT_MIN,
                                   FLOAT_MAX);
            });
        });
    }
};

template <>
class uKernel<KAIKernelTag::I4_NEON_GROUP_ASYM_F32> : public uKernelBase {
private:
    size_t nr, kr, sr;
    using uKernelInterfaceType = kai_matmul_clamp_f32_qsi8d32p_qai4c32p_ukernel;

    static constexpr uKernelInterfaceType dotprodInterface{
        kai_get_m_step_matmul_clamp_f32_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_n_step_matmul_clamp_f32_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_mr_matmul_clamp_f32_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_nr_matmul_clamp_f32_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_kr_matmul_clamp_f32_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_sr_matmul_clamp_f32_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_dst_offset_matmul_clamp_f32_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_get_dst_size_matmul_clamp_f32_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod,
        kai_run_matmul_clamp_f32_qsi8d32p1x8_qai4c32p4x8_1x4_neon_dotprod};

    static constexpr uKernelInterfaceType i8mmInterface{
        kai_get_m_step_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_n_step_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_mr_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_nr_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_kr_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_sr_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_lhs_packed_offset_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_rhs_packed_offset_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_dst_offset_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_get_dst_size_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm,
        kai_run_matmul_clamp_f32_qsi8d32p4x8_qai4c32p4x8_8x4_neon_i8mm};

    size_t group_size = 0;

    static const uKernelInterfaceType& getuKernelInterface(size_t M) {
        return (M > 1 && hasArmISASupport(ArmISA::I8MM)) ? i8mmInterface : dotprodInterface;
    }

public:
    uKernel(size_t N, size_t K, const MemoryArgs& memory, MemoryPtr& rhsPackedMem, MemoryPtr& lhsPackedMem)
        : uKernelBase(N, K, memory, rhsPackedMem, lhsPackedMem) {
        OPENVINO_ASSERT(dotprodInterface.get_nr() == i8mmInterface.get_nr());
        nr = dotprodInterface.get_nr();
        OPENVINO_ASSERT(dotprodInterface.get_kr() == i8mmInterface.get_kr());
        kr = dotprodInterface.get_kr();
        OPENVINO_ASSERT(dotprodInterface.get_sr() == i8mmInterface.get_sr());
        sr = dotprodInterface.get_sr();

        const auto scalesDims = memory.at(ARG_WEI | ARG_ATTR_SCALES)->getDesc().getShape().getDims();
        this->group_size = K / scalesDims[1];
    }

    size_t getRHSPackedSize() override {
        return kai_get_rhs_packed_size_rhs_pack_nxk_qai4c32p_qau4c32s0s1_f32_f32_f32_neon(N, K, nr, kr, group_size);
    }

    static std::pair<bool, std::string> supports(const FCConfig& config, size_t K) {
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_SRC)->getPrecision() == ov::element::f32, "Source must be f32.")
        KAI_KERNEL_SUPPORTS(config.descs.at(ARG_WEI)->getPrecision() == ov::element::u4, "Weights must be u4.")
        const auto scalesIt = config.descs.find(ARG_WEI | ARG_ATTR_SCALES);
        KAI_KERNEL_SUPPORTS(scalesIt != config.descs.end() && scalesIt->second != nullptr && !scalesIt->second->empty(),
                            "Quantized weights require scales.")
        KAI_KERNEL_SUPPORTS(isGroupQuantizationEnabled(config), "Group kernel requires group quantization.")
        const auto scalesDims = scalesIt->second->getShape().getDims();
        KAI_KERNEL_SUPPORTS(K % scalesDims[1] == 0, "Invalid scales shape for group quantization.")
        const auto gs = K / scalesDims[1];
        KAI_KERNEL_SUPPORTS(gs % 32 == 0, "Group size must be a multiple of 32. Got " + std::to_string(gs) + ".")
        KAI_KERNEL_SUPPORTS(isAsymmetricQuantizationEnabled(config),
                            "INT4 asymmetric group quantization requires weight zero-points.")
        const auto zpDesc = config.descs.at(ARG_WEI | ARG_ATTR_ZERO_POINTS);
        KAI_KERNEL_SUPPORTS(zpDesc->getShape().getDims() == scalesDims,
                            "Zero-point and scale tensors must have the same shape.")
        const auto zpPrec = zpDesc->getPrecision();
        KAI_KERNEL_SUPPORTS(zpPrec == ov::element::u4, "INT4 asymmetric group KleidiAI kernel expects u4 zero-points.")
        KAI_KERNEL_SUPPORTS(!config.attrs.weightsNonTransposed,
                            "INT4 asymmetric group kernel supports only NxK weights.")

        return std::make_pair(true, " ");
    }

    void packWeights(const MemoryArgs& memory, bool isTransposed) override {
        MemoryCPtr weightsMemory = memory.at(ARG_WEI);
        std::vector<float> biasTemporaryMem, scaleTemporaryMem;
        float* biasPtr = getBiasAsFloat(biasTemporaryMem);
        float* scalePtr = getScalesAsFloat(scaleTemporaryMem, isTransposed);

        const size_t groups_per_row = K / group_size;
        const size_t num_zero_points = N * groups_per_row;
        const size_t weight_bytes = N * K / 2;

        const auto* rhs_qau4_s1s0 = weightsMemory->getDataAs<uint8_t>();

        std::vector<uint8_t> rhs_qau4_s0s1(weight_bytes);
        for (size_t i = 0; i < weight_bytes; ++i) {
            const uint8_t b = rhs_qau4_s1s0[i];

            rhs_qau4_s0s1[i] = static_cast<uint8_t>(((b & 0x0FU) << 4) | ((b & 0xF0U) >> 4));
        }

        // Read a logical U4 value from OpenVINO's packed s1s0 storage.
        auto read_u4_s1s0 = [](const uint8_t* data, size_t index) -> uint8_t {
            const uint8_t b = data[index / 2];

            return (index & 1U) ? ((b >> 4) & 0x0FU) : (b & 0x0FU);
        };
        const auto rhsZeroPointsMem = memory.at(ARG_WEI | ARG_ATTR_ZERO_POINTS);
        const auto* zp_qau4_s1s0 = rhsZeroPointsMem->getDataAs<uint8_t>();

        std::vector<float> zero_points_f32(num_zero_points);

        for (size_t i = 0; i < num_zero_points; ++i) {
            const int32_t zp_signed = static_cast<int32_t>(read_u4_s1s0(zp_qau4_s1s0, i)) - 8;

            zero_points_f32[i] = -static_cast<float>(zp_signed) * scalePtr[i];
        }

        kai_rhs_pack_nxk_qai4c32p_params params{};
        params.lhs_zero_point = 1;
        params.rhs_zero_point = 8;

        kai_run_rhs_pack_nxk_qai4c32p_qau4c32s0s1_f32_f32_f32_neon(1,
                                                                   N,
                                                                   K,
                                                                   nr,
                                                                   kr,
                                                                   sr,
                                                                   group_size,
                                                                   rhs_qau4_s0s1.data(),
                                                                   zero_points_f32.data(),
                                                                   biasPtr,
                                                                   scalePtr,
                                                                   rhsPackedMem->getData(),
                                                                   0,
                                                                   &params);
    }

    [[nodiscard]] KAIKernelTag getKernelTag() const override {
        return KAIKernelTag::I4_NEON_GROUP_ASYM_F32;
    }

    [[nodiscard]] size_t getMStep(size_t m) const override {
        return getuKernelInterface(m).get_m_step();
    }

    size_t getLHSPackedSize(size_t m) override {
        const auto& ukernel = getuKernelInterface(m);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qsi8d32pscalef32_f32_neon(m_step, K, group_size, mr, kr, sr);
        return ((m + m_step - 1) / m_step) * packedlhs_block_in_bytes;
    }

    void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                 ov::intel_cpu::Dim M,
                 ov::intel_cpu::Dim K,
                 ov::intel_cpu::MemoryPtr dstMem,
                 ov::intel_cpu::MemoryPtr srcMem) override {
        auto* lhs = srcMem->getDataAs<float>();
        auto* dst = dstMem->getDataAs<float>();

        auto* lhs_packed = lhsPackedMem->getDataAs<int8_t>();
        auto* rhs_packed = rhsPackedMem->getDataAs<int8_t>();

        const auto& ukernel = getuKernelInterface(M);
        const size_t mr = ukernel.get_mr();
        const size_t m_step = ukernel.get_m_step();
        const size_t n_step = ukernel.get_n_step();
        const size_t m_blocks = (M + m_step - 1) / m_step;
        const size_t n_blocks = (N + n_step - 1) / n_step;
        const size_t packedlhs_block_in_bytes =
            kai_get_lhs_packed_size_lhs_quant_pack_qsi8d32pscalef32_f32_neon(m_step, K, group_size, mr, kr, sr);

        const size_t lhs_stride = K * sizeof(float);
        const size_t dst_stride_row = N * sizeof(float);
        const size_t dst_stride_col = sizeof(float);

        ParallelNestingContext nested_context;

        cpu_parallel->parallel_for(m_blocks, [&](size_t m_blk) {
            const size_t m_start = m_blk * m_step;
            const size_t m_iter = std::min(M - m_start, m_step);

            auto* lhs_packed_block = lhs_packed + m_blk * packedlhs_block_in_bytes;

            kai_run_lhs_quant_pack_qsi8d32pscalef32_f32_neon(m_iter,
                                                             K,
                                                             group_size,
                                                             mr,
                                                             kr,
                                                             sr,
                                                             0,
                                                             lhs + m_start * K,
                                                             lhs_stride,
                                                             lhs_packed_block);

            cpu_parallel->parallel_for(n_blocks, [&](size_t n_blk) {
                const size_t n_start = n_blk * n_step;
                const size_t n_iter = std::min(N - n_start, n_step);

                const size_t rhs_packed_offset = ukernel.get_rhs_packed_offset(n_start, K, group_size);
                const size_t dst_offset = ukernel.get_dst_offset(m_start, n_start, dst_stride_row);

                const auto* rhs_ptr = static_cast<const void*>(rhs_packed + rhs_packed_offset);
                auto* dst_ptr = dst + dst_offset / sizeof(float);

                ukernel.run_matmul(m_iter,
                                   n_iter,
                                   K,
                                   group_size,
                                   lhs_packed_block,
                                   rhs_ptr,
                                   dst_ptr,
                                   dst_stride_row,
                                   dst_stride_col,
                                   FLOAT_MIN,
                                   FLOAT_MAX);
            });
        });
    }
};

kaiFactory::kaiFactory() {
    registry = {REGISTER_KERNEL(KAIKernelTag::F32_NEON_MLA),
                REGISTER_KERNEL(KAIKernelTag::F16_NEON_MLA),
                REGISTER_KERNEL(KAIKernelTag::I4_NEON_GROUP_ASYM_F16),
                REGISTER_KERNEL(KAIKernelTag::I4_NEON_GROUP_SYM_F16),
                REGISTER_KERNEL(KAIKernelTag::I4_NEON_GROUP_ASYM_F32),
                REGISTER_KERNEL(KAIKernelTag::I4_NEON_GROUP_SYM_F32),
                REGISTER_KERNEL(KAIKernelTag::I4_NEON_CHANNEL_SYM_F32),
                REGISTER_KERNEL(KAIKernelTag::I4_NEON_CHANNEL_SYM_F16),
                REGISTER_KERNEL(KAIKernelTag::I8_NEON_CHANNEL_SYM_F32),
                REGISTER_KERNEL(KAIKernelTag::I8_NEON_CHANNEL_SYM_F16)};
}
ConstructorFuncPtr kaiFactory::getKernelBuilder(const FCConfig& config, size_t K) {
    for (const auto& [isSupported, constructor] : registry) {
        if (std::get<0>(isSupported(config, K))) {
            return constructor;
        }
    }
    return nullptr;
}
}  // namespace ov::intel_cpu::kai_common
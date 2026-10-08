#pragma once
#include <functional>
#include <variant>

#include "kai/ukernels/matmul/matmul_clamp_f16_f16_f16p/kai_matmul_clamp_f16_f16_f16p_interface.h"
#include "kai/ukernels/matmul/matmul_clamp_f16_qai8dxp_qsi4cxp/kai_matmul_clamp_f16_qai8dxp_qsi4cxp_interface.h"
#include "kai/ukernels/matmul/matmul_clamp_f16_qai8dxp_qsi8cxp/kai_matmul_clamp_f16_qai8dxp_qsi8cxp_interface.h"
#include "kai/ukernels/matmul/matmul_clamp_f16_qsi8d32p_qai4c32p/kai_matmul_clamp_f16_qsi8d32p_qai4c32p_interface.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_f32_f32p/kai_matmul_clamp_f32_f32_f32p_interface.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp_qsi4c32p_interface.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp_qsi4cxp_interface.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp_qsi8cxp_interface.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qsi8d32p_qai4c32p/kai_matmul_clamp_f32_qsi8d32p_qai4c32p_interface.h"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
namespace ov::intel_cpu::kai_common {

// Each tag corresponds to one KernelInetrface below
enum class KAIKernelTag : std::uint8_t {
    F32_NEON_MLA,
    I8_NEON_CHANNEL_SYM_F32,
    I4_NEON_CHANNEL_SYM_F32,
    I4_NEON_GROUP_SYM_F32,
    I4_NEON_GROUP_ASYM_F32,
    I4_NEON_GROUP_ASYM_F16,
    I4_NEON_GROUP_SYM_F16,
    F16_NEON_MLA,
    I8_NEON_CHANNEL_SYM_F16,
    I4_NEON_CHANNEL_SYM_F16
};
using KernelInterface = std::variant<kai_matmul_clamp_f32_f32_f32p_ukernel,
                                     kai_matmul_clamp_f32_qai8dxp_qsi8cxp_ukernel,
                                     kai_matmul_clamp_f32_qai8dxp_qsi4cxp_ukernel,
                                     kai_matmul_clamp_f32_qai8dxp_qsi4c32p_ukernel,
                                     kai_matmul_clamp_f32_qsi8d32p_qai4c32p_ukernel,
                                     kai_matmul_clamp_f16_qsi8d32p_qai4c32p_ukernel,
                                     kai_matmul_clamp_f16_f16_f16p_ukernel,
                                     kai_matmul_clamp_f16_qai8dxp_qsi8cxp_ukernel,
                                     kai_matmul_clamp_f16_qai8dxp_qsi4cxp_ukernel>;
class uKernelBase {
protected:
    size_t N = 0UL, K = 0UL;
    const MemoryArgs& memory;
    MemoryPtr& rhsPackedMem;
    MemoryPtr& lhsPackedMem;

public:
    uKernelBase(size_t N, size_t K, const MemoryArgs& memory, MemoryPtr& rhsPackedMem, MemoryPtr& lhsPackedMem);
    virtual ~uKernelBase() = default;
    float* getBiasAsFloat(std::vector<float>& biasMem);
    float* getScalesAsFloat(std::vector<float>& scalesMem, bool isTransposed);
    [[nodiscard]] virtual KAIKernelTag getKernelTag() const = 0;
    virtual void execute(const ov::intel_cpu::CpuParallelPtr& cpu_parallel,
                         ov::intel_cpu::Dim M,
                         ov::intel_cpu::Dim K,
                         ov::intel_cpu::MemoryPtr dstMem,
                         ov::intel_cpu::MemoryPtr srcMem) = 0;
    virtual size_t getRHSPackedSize() = 0;
    virtual void packWeights(const MemoryArgs& memory, bool isTransposed) = 0;
    virtual size_t getLHSPackedSize([[maybe_unused]] size_t m) = 0;
    // Row block (m_step) of the micro-kernel that execute() selects for an M-row problem:
    // execute() LHS-packs and computes M in blocks of this many rows.
    [[nodiscard]] virtual size_t getMStep(size_t m) const = 0;
};

template <KAIKernelTag tag>
class uKernel;

using SupportFuncPtr = std::pair<bool, std::string> (*)(const FCConfig&, size_t);
using ConstructorFuncPtr =
    std::function<std::unique_ptr<uKernelBase>(size_t, size_t, const MemoryArgs&, MemoryPtr&, MemoryPtr&)>;
class kaiFactory {
    std::vector<std::tuple<SupportFuncPtr, ConstructorFuncPtr>> registry;

public:
    kaiFactory();
    ConstructorFuncPtr getKernelBuilder(const FCConfig& config, size_t K);
};
}  // namespace ov::intel_cpu::kai_common

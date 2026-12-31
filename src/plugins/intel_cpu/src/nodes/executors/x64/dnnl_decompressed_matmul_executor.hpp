// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <oneapi/dnnl/dnnl_threadpool_iface.hpp>
#include <optional>
#include <unordered_map>
#include <vector>

#include "cpu_memory.h"
#include "nodes/executors/dnnl/dnnl_post_op_data.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/kernels/x64/weight_decompression/weight_decompression_kernel.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu {

// Generic plugin-side tiled weight decompression + oneDNN matmul executor.
// Weight format packing and decompression are delegated to WeightDecompressionKernel,
// allowing new low-precision formats to be added without changing this executor.
class DnnlDecompressedMatMulExecutor : public Executor {
public:
    DnnlDecompressedMatMulExecutor(FCAttrs attrs, const MemoryArgs& memory, ExecutorContext::CPtr context);

    static bool supports(const FCConfig& config);

    bool update(const MemoryArgs& memory) override;
    void execute(const MemoryArgs& memory) override;

    [[nodiscard]] impl_desc_type implType() const override {
        return m_implType;
    }

    void moveMemToNumaNode([[maybe_unused]] int numaNodeID) override {}

private:
    struct TileInfo {
        size_t n0 = 0;
        size_t nb = 0;
        size_t nb_stride = 0;
        size_t wei_offset = 0;
        size_t scale_offset = 0;
        size_t zp_offset = 0;
    };

    void prepackWeights(const MemoryArgs& memory);
    void prepackScalesAndZp(const MemoryArgs& memory);
    void createMatMulPrimitives(size_t M, const MemoryArgs& memory);
    void createPostOpsPrimitive(size_t M, const MemoryArgs& memory);

    FCAttrs m_attrs;
    ExecutorContext::CPtr m_context;

    size_t m_OC = 0;
    size_t m_IC = 0;
    size_t m_N_blk = 64;
    size_t m_nAlignment = 16;
    ov::element::Type m_srcPrc = ov::element::f32;
    ov::element::Type m_weiPrc = ov::element::dynamic;
    ov::element::Type m_dstPrc = ov::element::f32;
    ov::element::Type m_biasPrc = ov::element::dynamic;
    bool m_hasBias = false;
    bool m_isScalarBias = false;

    bool m_withScales = false;
    bool m_isScalarScale = false;
    size_t m_scaleGroups = 1;

    bool m_withZp = false;
    bool m_isScalarZp = false;
    size_t m_zpGroups = 1;

    size_t m_numGroups = 1;
    size_t m_groupSize = 1;

    std::vector<TileInfo> m_tiles;
    MemoryPtr m_packedWei;
    std::vector<float> m_packedScales;
    std::vector<float> m_packedZp;

    std::shared_ptr<WeightDecompressionKernel> m_decompKernel;

    bool m_fusePostOpsInMatMul = true;
    size_t m_curM = 0;
    impl_desc_type m_implType = impl_desc_type::undef;

    dnnl::matmul::primitive_desc m_bodyPd;
    dnnl::matmul m_bodyPrim;
    dnnl::matmul::primitive_desc m_tailPd;
    dnnl::matmul m_tailPrim;
    bool m_hasTail = false;

    // Fallback post-ops primitive when non-activation post-ops (binary, FQ, depthwise) are present
    dnnl::eltwise_forward m_postOpsPrim;
    std::unordered_map<int, dnnl::memory> m_postOpsArgs;
    std::optional<DnnlPrimitiveAttrs> m_postOpsData;

    std::unique_ptr<dnnl::threadpool_interop::threadpool_iface> m_singleTp;
    std::vector<dnnl::stream> m_singleStreams;
    dnnl::stream m_stream;

    size_t m_bTileBytesAligned = 0;
    size_t m_dnnlScratchBytesAligned = 0;
    size_t m_threadScratchBytes = 0;
    MemoryPtr m_threadScratch;
};

}  // namespace ov::intel_cpu

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <vector>

#include "memory_desc/dnnl_memory_desc.h"
#include "nodes/executors/dnnl/dnnl_aliases.hpp"
#include "nodes/executors/dnnl/dnnl_shape_agnostic_data.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/matmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/type/element_type.hpp"
#include "thread_pool_imp.hpp"

namespace ov::intel_cpu {

class DnnlMatMulPrimitive {
    struct Key {
        DnnlMemoryDescCPtr src;
        DnnlMemoryDescCPtr wei;
        DnnlMemoryDescCPtr bias;
        DnnlMemoryDescCPtr dst;
        dnnl::primitive_attr attr;
        impl_desc_type implType;
        // priorities that choose the implementation when implType is undef, empty otherwise
        std::vector<impl_desc_type> implPriorities;
        bool transposeA = false;
        bool transposeB = false;
        bool fcSemantic = false;
        // run with a column-major copy of src (see useColMajorSrc in dnnl_matmul_primitive.cpp)
        bool colMajorSrc = false;

        [[nodiscard]] size_t hash() const;
        bool operator==(const Key& rhs) const;
    };

public:
    DnnlMatMulPrimitive(const Key& key,
                        const dnnl::engine& engine,
                        const std::shared_ptr<ThreadPool>& threadPool,
                        const std::vector<impl_desc_type>& implPriorities,
                        impl_desc_type defaultImplType);

    void execute(const dnnl_primitive_args& primArgs) const;

    [[nodiscard]] DnnlMemoryDescPtr srcDesc() const {
        return m_srcDesc;
    }

    // The src layout the oneDNN primitive reads: srcDesc(), or the column-major copy of it that execute() makes
    // (see useColMajorSrc in dnnl_matmul_primitive.cpp).
    [[nodiscard]] dnnl::memory::desc primitiveSrcDesc() const {
        return m_primDesc.src_desc();
    }

    [[nodiscard]] DnnlMemoryDescPtr dstDesc() const {
        return m_dstDesc;
    }

    [[nodiscard]] DnnlMemoryDescPtr weightsDesc() const {
        return m_weiDesc;
    }

    [[nodiscard]] DnnlMemoryDescPtr scratchPadDesc() const {
        return m_scratchPadDesc;
    }

    [[nodiscard]] impl_desc_type implType() const {
        return m_implType;
    }

    static bool useWeightsDecompressionImpl(ov::element::Type inputType, ov::element::Type weightsType);

    static DnnlShapeAgnosticDataPtr createShapeAgnosticData(const MatMulAttrs& attrs,
                                                            const MemoryArgs& memory,
                                                            const ExecutorContext::CPtr& context,
                                                            bool cacheWeights);

    static DnnlShapeAgnosticDataPtr createShapeAgnosticData(const FCAttrs& fcAttrs,
                                                            const MemoryArgs& memory,
                                                            const ExecutorContext::CPtr& context,
                                                            bool cacheWeights);

    static DnnlMemoryDescPtr makeTransposedWeightDescriptor(const DnnlMemoryDescPtr& srcDesc,
                                                            const DnnlMemoryDescPtr& dstDesc,
                                                            const MatMulAttrs& attrs);

    static std::shared_ptr<DnnlMatMulPrimitive> create(const MemoryArgs& memory,
                                                       const MatMulAttrs& attrs,
                                                       ExecutorContext::CPtr context,
                                                       const DnnlShapeAgnosticDataPtr& shapeAgnosticData);

private:
    static dnnl::primitive_desc createPrimitiveDescForKey(const Key& key,
                                                          const dnnl::engine& engine,
                                                          const std::vector<impl_desc_type>& implPriorities,
                                                          impl_desc_type defaultImplType);

    dnnl::stream m_stream;
    dnnl::primitive_desc m_primDesc;
    impl_desc_type m_implType;
    DnnlMemoryDescPtr m_srcDesc;
    DnnlMemoryDescPtr m_weiDesc;
    DnnlMemoryDescPtr m_dstDesc;
    DnnlMemoryDescPtr m_scratchPadDesc;
    dnnl::primitive m_prim;
    // Column-major src: the primitive reads a copy of src that m_srcReorder writes after its own scratchpad
    // (m_colMajorSrcOffset bytes into the scratchpad buffer).
    dnnl::memory::desc m_colMajorSrcDesc;
    dnnl::primitive m_srcReorder;
    size_t m_colMajorSrcOffset = 0;
};

using DnnlMatMulPrimitivePtr = std::shared_ptr<DnnlMatMulPrimitive>;

}  // namespace ov::intel_cpu

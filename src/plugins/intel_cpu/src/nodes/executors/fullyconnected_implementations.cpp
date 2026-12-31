// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>
#include <optional>
#include <vector>

#include "debug_messages.hpp"
#include "implementation_utils.hpp"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/convolution_config.hpp"
#include "nodes/executors/dnnl/dnnl_executor.hpp"
#include "nodes/executors/dnnl/dnnl_fullyconnected_primitive.hpp"
#include "nodes/executors/dnnl/dnnl_matmul_primitive.hpp"
#include "nodes/executors/dnnl/dnnl_shape_agnostic_data.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/executor_config.hpp"
#include "nodes/executors/executor_implementation.hpp"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/implementations.hpp"
#include "nodes/executors/matmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#if defined(OV_CPU_WITH_MLAS) && defined(OPENVINO_ARCH_X86_64)
#    include "nodes/executors/mlas/mlas_gemm.hpp"
#endif
#include "nodes/executors/precision_matcher.hpp"
#include "nodes/executors/precision_translation.hpp"
#include "nodes/executors/type_mask.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "utils/arch_macros.h"
#include "utils/debug_capabilities.h"
#include "utils/general_utils.h"
#include "utils/precision_support.h"

#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
#    include <common/memory_desc_wrapper.hpp>

#    include "cpu_types.h"
#    include "memory_desc/cpu_memory_desc_utils.h"
#    include "memory_desc/dnnl_memory_desc.h"
#    include "nodes/executors/dnnl/dnnl_convolution_primitive.hpp"
#    include "onednn/iml_type_mapper.h"
#endif

#if defined(OPENVINO_ARCH_X86_64)
#    include "nodes/executors/dnnl/dnnl_fp8_matmul_executor.hpp"
#    include "openvino/core/except.hpp"
#endif

#if defined(OV_CPU_WITH_KLEIDIAI)
#    include "nodes/executors/kleidiai/kleidiai_mm.hpp"
#endif

#if defined(OV_CPU_WITH_ACL)
#    include "nodes/executors/acl/acl_fullyconnected.hpp"
#    include "nodes/executors/acl/acl_lowp_fullyconnected.hpp"
#    include "nodes/executors/common/common_utils.hpp"
#endif

namespace ov::intel_cpu {

using namespace ov::element;
using namespace TypeMaskAlias;
using namespace executor;

using LayoutConfig = std::vector<LayoutType>;
static const LayoutConfig dnnlFCLayoutConfig{LayoutType::ncsp, LayoutType::ncsp, LayoutType::ncsp, LayoutType::ncsp};
static const LayoutConfig aclFCLayoutConfig{LayoutType::ncsp, LayoutType::ncsp, LayoutType::ncsp, LayoutType::ncsp};

// clang-format off
static const TypeMapping dnnlFCTypeMapping {
    // {src, wei, bia, dst}                                   pt<src, wei, bias, dst>
    {{_bf16, _bf16 | _f32, _any, _bf16 | _f32},               {bypass(), bypass(), use<3>(), bypass()}},
    {{_f16, _f16, _any, _f16 | _f32},                         {bypass(), bypass(), use<3>(), bypass()}},
    // integer precision outputs are not supported for float precision inputs
    {{_f32 | _bf16 | _f16, _any, _any, _i8 | _u8},            {bypass(), bypass(), use<0>(), use<0>()}},
    // compresses float weights which do not match input data precision
    {{_f32, _half_float, _any, _any},                  {bypass(), bypass(), use<0>(), use<0>()}},
    {{_bf16, _f16, _any, _any},                        {bypass(), bypass(), use<0>(), use<0>()}},
    {{_f16, _bf16, _any, _any},                        {bypass(), bypass(), use<0>(), use<0>()}},
    // quantization configuration
    // int8 inner_product does not support f16 output or bias (f16 output is only supported on X86_64 platforms)
#if defined(OPENVINO_ARCH_X86_64)
    {{_u8 | _i8, _i8, _u8 | _i8 | _i32 | _bf16 | _f32 | _dynamic, _u8 | _i8 | _i32 | _bf16 | _f16 | _f32}, {bypass(), bypass(), bypass(),  bypass()}},
#else
    {{_u8 | _i8, _i8, _u8 | _i8 | _i32 | _bf16 | _f32 | _dynamic, _u8 | _i8 | _i32 | _bf16 | _f32}, {bypass(), bypass(), bypass(),  bypass()}},
#endif
    {{_u8 | _i8, _i8, _f16, _u8 | _i8 | _i32 | _bf16 | _f32}, {bypass(), bypass(), just<f32>(), bypass()}},
    {{_u8 | _i8, _i8, _any, _any}, {bypass(), bypass(), just<f32>(), just<f32>()}},
    // compresses int weights (@todo more strict requrements for output precision?)
    {{_bf16, _u8 | _i8 | _nf4 | _u4 | _i4 | _f4e2m1 | _u2 | _u3, _any, _any},       {bypass(), bypass(), use<0>(), use<0>()},
     []() { return ov::with_cpu_x86_bfloat16(); }}, // Ticket 122347
    {{_bf16, _u8 | _i8 | _nf4 | _u4 | _i4 | _f4e2m1 | _u3, _any, _any},       {just<f32>(), bypass(), just<f32>(), just<f32>()}},
    {{_f32,  _u8 | _i8 | _nf4 | _u4 | _i4 | _f4e2m1 | _u2 | _u3, _any, _any},       {bypass(), bypass(), use<0>(), use<0>()}},
    // @todo should we fallback to FPXX instead of _f32?
    {{_any, _any, _any, _any},                                {just<f32>(), just<f32>(), just<f32>(), just<f32>()}},
    // @todo explicitly cover configuration limitations for oneDNN on ARM
};

static const TypeMapping aclFCTypeMapping {
    // {src, wei, bia, dst}                  pt<src, wei, bias, dst>
    {{_f32 | _f16, _f32 | _f16, _any, _any}, {bypass(), bypass(), use<0>(), use<0>()}},
    {{_any, _any, _any, _any},               {just<f32>(), just<f32>(), just<f32>(), just<f32>()}}
};

static const TypeMapping aclLowpFCTypeMapping {
    // {src, wei, bia, dst}                  pt<src, wei, bias, dst>
    {{_u8, _i8, _i32 | _dynamic, _u8},             {bypass(), bypass(), bypass(),  bypass()}},
    {{_i8, _i8, _i32 | _dynamic, _i8},             {bypass(), bypass(), bypass(),  bypass()}},
    {{_u8 | _i8, _i8, _any, _f32},                 {bypass(), bypass(), use<3>(), bypass()}}
};

#if defined(OV_CPU_WITH_KLEIDIAI)
static const TypeMapping kleidiaiFCTypeMapping {
    // {src, wei, bia, dst}                        pt<src, wei, bias, dst>
    // f32 weights are used as-is by the F32 NEON MLA kernel
    {{_f32, _f32, _any, _any},                     {bypass(), bypass(), use<0>(), use<0>()}},
    // Keep low-precision (compressed) weights intact so the dynamic-quant
    // KleidiAI kernels (i8 / i4 / u4, incl. group asymmetric) receive the
    // original weight precision instead of an upconverted f32 tensor.
    {{_f32, _i8 | _i4 | _u4, _any, _any},          {bypass(), bypass(), use<0>(), use<0>()}},
    // fallback
    {{_any, _any, _any, _any},                     {just<f32>(), just<f32>(), just<f32>(), just<f32>()}},
};
#endif

static const MappingNotation fcMappingNotation {
    {ARG_SRC,  0},
    {ARG_WEI,  1},
    {ARG_BIAS, 2},
    {ARG_DST,  3}
};

static const TypeMapping dnnlConvolutionTypeMapping {
    // {src, wei, bia, dst}                        pt<src, wei, bias, dst>
    {{_bf16, _bf16 | _f32, _any, _bf16 | _f32},    {bypass(), bypass(), use<3>(), bypass()}},
    {{_f16, _f16, _any, _f16 | _f32},              {bypass(), bypass(), use<3>(), bypass()}},
    // integer precision outputs are not supported for float precision inputs
    {{_f32 | _bf16 | _f16, _any, _any, _i8 | _u8}, {bypass(), bypass(), use<0>(), use<0>()}},
    // compresses float weights which do not match input data precision
    {{_f32, _half_float, _any, _any},       {bypass(), bypass(), use<0>(), use<0>()}},
    {{_bf16, _f16, _any, _any},             {bypass(), bypass(), use<0>(), use<0>()}},
    {{_f16, _bf16, _any, _any},             {bypass(), bypass(), use<0>(), use<0>()}},
    // quantization configuration
    {{_u8 | _i8, _i8, _any, _any},                 {bypass(), bypass(), use<3>(), bypass()}},
    // @todo should we fallback to _fxx instead of _f32 (currenly legacy logic is replicated)
    {{_any, _any, _any, _any},                     {just<f32>(), just<f32>(), just<f32>(), just<f32>()}},
};

static const TypeMapping dnnlMatMulTypeMapping {
    // {src, wei, bia, dst}                                   pt<src, wei, bias, dst>
    {{_bf16, _bf16 | _f32, _any, _bf16 | _f32},               {bypass(), bypass(), use<3>(), bypass()}},
    {{_f16, _f16, _any, _f16 | _f32},                         {bypass(), bypass(), use<3>(), bypass()}},
    // integer precision outputs are not supported for float precision inputs
    {{_f32 | _bf16 | _f16, _any, _any, _i8 | _u8},            {bypass(), bypass(), use<0>(), use<0>()}},
    // compresses float weights which do not match input data precision
    {{_f32, _half_float, _any, _any},                  {bypass(), bypass(), use<0>(), use<0>()}},
    {{_bf16, _f16, _any, _any},                        {bypass(), bypass(), use<0>(), use<0>()}},
    {{_f16, _bf16, _any, _any},                        {bypass(), bypass(), use<0>(), use<0>()}},
    // quantization configuration
    {{_u8 | _i8, _i8, _u8|_i8|_i32|_bf16|_f16|_f32|_dynamic, _u8|_i8|_i32|_bf16|_f16|_f32}, {bypass(), bypass(), bypass(),  bypass()}},
    {{_u8 | _i8, _i8, _any, _any},                            {bypass(), bypass(), just<f32>(), just<f32>()}},
    // compresses int weights
    {{_f32 | _bf16 | _f16, _u8 | _i8, _any, _any},            {bypass(), bypass(), use<0>(), use<0>()}},
    // fp8 weights are decompressed inside the matmul kernel
    {{_bf16, _f8e4m3 | _f8e5m2, _any, _any},                  {bypass(), bypass(), use<0>(), use<0>()},
     []() { return hasFp8WeightsDecompressionSupport(ov::element::bf16); }},
    {{_f16, _f8e4m3 | _f8e5m2, _any, _any},                   {bypass(), bypass(), use<0>(), use<0>()},
     []() { return hasFp8WeightsDecompressionSupport(ov::element::f16); }},
    // @todo should we fallback to FPXX instead of _f32?
    {{_any, _any, _any, _any},                                {just<f32>(), just<f32>(), just<f32>(), just<f32>()}},
    // @todo explicitly cover configuration limitations for oneDNN on ARM
};

// Native f8 x f8 matmul: src and weights keep their precision, the f32 / bf16 / f16 src is quantized to fp8 by the
// executor (dynamic or static scale, see Fp8ActivationQuantizationFC).
static const TypeMapping dnnlMatMulFp8TypeMapping {
    // {src, wei, bia, dst}                                   pt<src, wei, bias, dst>
    {{_f32 | _bf16 | _f16, _f8e4m3 | _f8e5m2, _any, _any},    {bypass(), bypass(), use<0>(), use<0>()}},
    {{_any, _any, _any, _any},                                {just<f32>(), just<f32>(), just<f32>(), just<f32>()}},
};
// clang-format on

// Native f8 x f8 matmul with fp8 weights: the executor quantizes the src to fp8 at runtime (with the static scale of
// the model or dynamically)
[[maybe_unused]] static inline bool useFp8NativeMatmul(const FCConfig& config) {
    if (!hasFp8NativeMatmulSupport() || config.attrs.dynamicQuantizationGroupSize == 0 ||
        !any_of(weiType(config), f8e4m3, f8e5m2)) {
        return false;
    }
    return any_of(srcType(config), f32, bf16, f16);
}

[[maybe_unused]] static inline bool noWeightsDecompression(const FCConfig& config) {
    // fp8 weights are decompressed by dnnl::matmul rather than by the dnnl FC primitive, or consumed as is by
    // the native fp8 matmul
    const bool fp8Decompression = any_of(weiType(config), f8e4m3, f8e5m2) &&
                                  (DnnlMatMulPrimitive::useWeightsDecompressionImpl(srcType(config), weiType(config)) ||
                                   useFp8NativeMatmul(config));
    return !fp8Decompression &&
           !DnnlFCPrimitive::useWeightsDecompressionImpl(srcType(config), weiType(config), config.attrs.modelType);
}

[[maybe_unused]] static inline bool noSparseDecompression(const FCConfig& config) {
    return !(config.attrs.sparseWeights);
}

[[maybe_unused]] static inline bool noPostOps(const FCConfig& config) {
    return config.attrs.postOps.empty();
}

[[maybe_unused]] static inline bool dnnlMatMulSupportedPrecision(const FCConfig& config) {
    // support regular float type matmul
    if (any_of(srcType(config), f32, f16, bf16) && any_of(weiType(config), f32, f16, bf16)) {
        return true;
    }
    // i32 can be up converted to f32
    if (any_of(srcType(config), i32) && any_of(weiType(config), i32)) {
        return true;
    }
    // bf16/f16 activations with fp8 weights decompression
    if (any_of(weiType(config), f8e4m3, f8e5m2)) {
        return DnnlMatMulPrimitive::useWeightsDecompressionImpl(srcType(config), weiType(config));
    }
    // support integer type quantization matmul
    return any_of(srcType(config), u8, i8) && any_of(weiType(config), u8, i8);
}

struct CreateOptimalConfigDefault {
    std::optional<ConvConfig> operator()(const ConvConfig& config) const {
        return createOptimalConfigCommon(config, dnnlMatMulTypeMapping, dnnlFCLayoutConfig, fcMappingNotation);
    }
};

// to keep OV_CPU_INSTANCE macros aligned
// clang-format off
template <>
const std::vector<ExecutorImplementation<FCAttrs>>& getImplementations() {
    static const std::vector<ExecutorImplementation<FCAttrs>> fullyconnectedImplementations {
        OV_CPU_INSTANCE_MLAS_X64(
            "fullyconnected_mlas",
            ExecutorType::Mlas,
            OperationType::MatMul,
            // supports
            [](const FCConfig& config) -> bool {
                // @todo probably there is no need of having implementation name in the debug message
                // since it can be distinguished from the context of other logs anyway.
                VERIFY(noPostOps(config), UNSUPPORTED_POST_OPS);
                VERIFY(noSparseDecompression(config), UNSUPPORTED_SPARSE_WEIGHTS);
                VERIFY(noWeightsDecompression(config), UNSUPPORTED_WEIGHTS_DECOMPRESSION);
                VERIFY(all_of(f32, srcType(config), weiType(config), dstType(config)), UNSUPPORTED_SRC_PRECISIONS);
                VERIFY(MlasGemmExecutor::supports(config), UNSUPPORTED_BY_EXECUTOR);
                VERIFY(weiRank(config) <= 3U, UNSUPPORTED_WEI_RANK);
                VERIFY(weiRank(config) != 3U || weiDims(config)[0] <= 1, UNSUPPORTED_WEI_RANK);
                return true;
            },
            HasNoOptimalConfig<FCAttrs>{},
            AcceptsAnyShape<FCAttrs>,
            CreateDefault<MlasGemmExecutor, FCAttrs>{}
            )
        OV_CPU_INSTANCE_X64(
            "convolution_1x1_dnnl",
            ExecutorType::Dnnl,
            OperationType::Convolution,
            // supports
            [](const FCConfig& config) -> bool {
                VERIFY(noSparseDecompression(config), UNSUPPORTED_SPARSE_WEIGHTS);
                VERIFY(noWeightsDecompression(config), UNSUPPORTED_WEIGHTS_DECOMPRESSION);
                auto getOffset0 = [](const MemoryDescPtr& desc) {
                    DnnlMemoryDescCPtr dnnlDesc = MemoryDescUtils::convertToDnnlMemoryDesc(desc);
                    dnnl::impl::memory_desc_wrapper wrapped(dnnlDesc->getDnnlDesc().get());
                    return wrapped.offset0();
                };

                VERIFY(ov::with_cpu_x86_avx512_core(), UNSUPPORTED_ISA);
                VERIFY(srcType(config) == ov::element::f32, UNSUPPORTED_SRC_PRECISIONS);
                // disable rank=4:
                // if layout is nhwc:
                //   A matrix: N * IC * H * W --> N * (IC*H*W), the M, N', K of matrix multiply will be:
                //   M = 1, K = (IC*H*W), when M = 1 it should not be efficient since acts as a vector multiply
                // if layout is nchw/nChw16c: brg1x1 not support. Although jit supports, it should have similar
                //   problems with the above.
                VERIFY(any_of(srcRank(config), 2U, 3U), UNSUPPORTED_SRC_RANK);
                VERIFY(weiRank(config) == 2, UNSUPPORTED_WEI_RANK);
                // brg convolution does not support stride
                VERIFY(getOffset0(config.descs.at(ARG_DST)) == 0, UNSUPPORTED_DST_STRIDES);
                return true;
            },
            // createOptimalConfig
            [](const FCConfig& config) -> std::optional<executor::Config<FCAttrs>> {
                // @todo use dnnlConvolutionLayoutConfig after one is implemented
                return createOptimalConfigCommon(config,
                                                 dnnlConvolutionTypeMapping,
                                                 dnnlFCLayoutConfig,
                                                 fcMappingNotation);
            },
            // acceptsShapes
            []([[maybe_unused]] const FCAttrs& attrs,
               const MemoryArgs& memory) -> bool {
                const auto inRank = memory.at(ARG_SRC)->getShape().getRank();
                const auto& inDims = memory.at(ARG_SRC)->getShape().getDims();
                const auto& weightDims = memory.at(ARG_WEI)->getShape().getDims();
                // for original inner product semantics:
                //  when input is 2D tensor -> M in oneDNN will map to widthInConv
                //  when input is 3D tensor -> M in oneDNN will map to widthInConv*minibatch
                // currently nwc mapping in brg::
                //  when input is 2D tensor -> widthInConv will map to 'w', 'n' will be 1
                //  when input is 3D tensor -> widthInConv will map to 'w', 'n' will be minibatch
                Dim widthInConv = inDims[inRank - 2];
                Dim K = inDims[inRank - 1];
                Dim N = weightDims[0];

                const auto& weightsSize = memory.at(ARG_WEI)->getDesc().getCurrentMemSize();
                // Disable Conv1x1 when weight size >= 16M to avoid different weight layout when having different input
                // activation shapes. As a consuquence, peak memory consumption in LLM can be decreased.
                VERIFY(weightsSize < (16 * 1 << 20), " weights size is to big");
                const bool width_in_range = widthInConv >= 2 && widthInConv <= 3136;
                const bool k_in_range = K >= 96 && K <= 4096;
                const bool n_in_range = N >= 96 && N <= K * 4;
                const bool all_conditions_met = width_in_range && k_in_range && n_in_range;
                VERIFY(all_conditions_met, HEURISTICS_MISMATCH);

                return true;
            },
            // create
            [](const FCAttrs& attrs,
               const MemoryArgs& memory,
               const ExecutorContext::CPtr& context) -> ExecutorPtr {
                struct ConvolutionInstantiator {
                    std::shared_ptr<DnnlConvolutionPrimitive> operator()(
                        const MemoryArgs& memory,
                        const FCAttrs& attrs,
                        const ExecutorContext::CPtr& context,
                        const std::shared_ptr<DnnlShapeAgnosticData>& shareAgnosticData) const {

                        const bool fcSemantic = true;
                        const bool hasBias = !memory.at(ARG_BIAS)->getDesc().empty();
                        ConvAttrs convAttrs{{1}, {0}, {0}, {0},
                                            AutoPaddingType::None, hasBias, attrs.weightsNonTransposed,
                                            false, false, fcSemantic, false, ZeroPointsType::None, {}, attrs.postOps};

                        auto primitive =
                            DefaultInstantiator<DnnlConvolutionPrimitive, ConvAttrs, DnnlShapeAgnosticData>{}(
                            memory,
                            convAttrs,
                            context,
                            shareAgnosticData);

                        // only brgconv_avx512_1x1 primitive is acceptable from the performance perspective
                        if (!primitive || primitive->implType() != brgconv_avx512_1x1) {
                            return nullptr;
                        }

                        return primitive;
                    }
                };

                return std::make_shared<
                    DnnlExecutor<DnnlConvolutionPrimitive, FCAttrs, DnnlShapeAgnosticData, ConvolutionInstantiator>>(
                    attrs,
                    memory,
                    context,
                    false);
            })
        OV_CPU_INSTANCE_ACL(
            "fullyconnected_acl",
            ExecutorType::Acl,
            OperationType::FullyConnected,
            // supports
            [](const FCConfig& config) -> bool {
                VERIFY(noSparseDecompression(config), UNSUPPORTED_SPARSE_WEIGHTS);
                VERIFY(noWeightsDecompression(config), UNSUPPORTED_WEIGHTS_DECOMPRESSION);
                VERIFY(ACLFullyConnectedExecutor::supports(config), UNSUPPORTED_BY_EXECUTOR);

                return true;
            },
            // createOptimalConfig
            [](const FCConfig& config) -> std::optional<executor::Config<FCAttrs>> {
                return createOptimalConfigCommon(config,
                                                 aclFCTypeMapping,
                                                 aclFCLayoutConfig,
                                                 fcMappingNotation);
            },
            AcceptsAnyShape<FCAttrs>,
            CreateDefault<ACLFullyConnectedExecutor, FCAttrs>{}
            )
        OV_CPU_INSTANCE_ACL(
            "fullyconnected_acl_lowp",
            ExecutorType::Acl,
            OperationType::FullyConnected,
            // supports
            [](const FCConfig& config) -> bool {
                VERIFY(noSparseDecompression(config), UNSUPPORTED_SPARSE_WEIGHTS);
                VERIFY(noWeightsDecompression(config), UNSUPPORTED_WEIGHTS_DECOMPRESSION);
                VERIFY(ACLLowpFullyConnectedExecutor::supports(config), UNSUPPORTED_BY_EXECUTOR);

                return true;
            },
            // createOptimalConfig
            [](const FCConfig& config) -> std::optional<executor::Config<FCAttrs>> {
                return createOptimalConfigCommon(config,
                                                 aclLowpFCTypeMapping,
                                                 aclFCLayoutConfig,
                                                 fcMappingNotation);
            },
            // acceptsShapes
            []([[maybe_unused]] const FCAttrs& attrs,
               const MemoryArgs& memory) -> bool {
                const auto dequantizationScales = getDeQuantizedScales(memory);
                bool isPerChannelQuantization = dequantizationScales.size() > 1;
                // per-channel quantization is not unsupported by ACL
                return !isPerChannelQuantization;
            },
            CreateDefault<ACLLowpFullyConnectedExecutor, FCAttrs>{}
            )
        OV_CPU_INSTANCE_KLEIDIAI(
            "fullyconnected_kleidiai",
            ExecutorType::Kleidiai,
            OperationType::MatMul,
            // supports
            [](const FCConfig& config) -> bool {
                VERIFY(noSparseDecompression(config), UNSUPPORTED_SPARSE_WEIGHTS);
                VERIFY(all_of(f32, srcType(config), dstType(config)), UNSUPPORTED_SRC_PRECISIONS);
                VERIFY(any_of(weiType(config), f32, i8, i4, u4), UNSUPPORTED_WEI_PRECISIONS);
                VERIFY(implication(hasBias(config), biaType(config) == f32), UNSUPPORTED_SRC_PRECISIONS);
                VERIFY(weiRank(config) == 2U, UNSUPPORTED_WEI_RANK);
                VERIFY(MatMulKleidiAIExecutor::supports(config), UNSUPPORTED_BY_EXECUTOR);

                return true;
            },
            // createOptimalConfig
            [](const FCConfig& config) -> std::optional<executor::Config<FCAttrs>> {
                return createOptimalConfigCommon(config,
                                                 kleidiaiFCTypeMapping,
                                                 dnnlFCLayoutConfig,
                                                 fcMappingNotation);
            },
            AcceptsAnyShape<FCAttrs>,
            CreateDefault<MatMulKleidiAIExecutor, FCAttrs>{}
            )
        OV_CPU_INSTANCE_DNNL_X64(
            "fullyconnected_dnnl_matmul_fp8",
            ExecutorType::Dnnl,
            OperationType::MatMul,
            // supports
            [](const FCConfig& config) -> bool {
                const bool supported = [&]() -> bool {
                    VERIFY(useFp8NativeMatmul(config), UNSUPPORTED_SRC_WEI_PRECISIONS);
                    // the type mapping turns any other dst (e.g. u8 / i8 of a fused FakeQuantize) into a float one
                    VERIFY(none_of(dstType(config), f8e4m3, f8e5m2), UNSUPPORTED_DST_PRECISIONS);
                    VERIFY(weiRank(config) == 2U, UNSUPPORTED_WEI_RANK);
                    VERIFY(noSparseDecompression(config), UNSUPPORTED_SPARSE_WEIGHTS);
                    return true;
                }();
                // with the static fp8 src quantization the FC src is the unquantized x:
                // no other implementation can apply it
                OPENVINO_ASSERT(supported || none_of(config.attrs.fp8StaticSrcQuant.type, f8e4m3, f8e5m2),
                                "The static fp8 src quantization requires the native fp8 matmul");
                return supported;
            },
            // createOptimalConfig
            [](const FCConfig& config) -> std::optional<executor::Config<FCAttrs>> {
                return createOptimalConfigCommon(config,
                                                 dnnlMatMulFp8TypeMapping,
                                                 dnnlFCLayoutConfig,
                                                 fcMappingNotation);
            },
            // Every shape is accepted: f32 activations have no other fp8 executor to fall back to, all the
            // restrictions are checked by FullyConnected::isSupportedCompressedOperation() and supports().
            AcceptsAnyShape<FCAttrs>,
            // create
            [](const FCAttrs& attrs,
               const MemoryArgs& memory,
               const ExecutorContext::CPtr& context) -> ExecutorPtr {
                const bool hasBias = !memory.at(ARG_BIAS)->getDesc().empty();
                MatMulAttrs matMulAttrs {
                    false,
                    true,
                    hasBias,
                    attrs.weightsNonTransposed,
                    false,
                    true,
                    true,
                    0,
                    {},
                    attrs.postOps
                };
                // f32 / bf16 / f16 src: quantized by the executor, with the static scale of the model or dynamically.
                // Dynamic: the fp8 weights have per-OC scales, so one activation scale per token (group = IC).
                DnnlFp8MatMulExecutor::SrcQuantization quantization;
                if (any_of(attrs.fp8StaticSrcQuant.type, f8e4m3, f8e5m2)) {
                    quantization.type = attrs.fp8StaticSrcQuant.type;
                    quantization.scale = attrs.fp8StaticSrcQuant.scale;
                    matMulAttrs.fp8SrcScale = attrs.fp8StaticSrcQuant.dequantScale;
                } else {
                    // e4m3 also for e5m2 weights: more precision, the per-token scale covers the range
                    quantization.type = f8e4m3;
                    // the weights memory is [OC, IC]
                    quantization.groupSize = memory.at(ARG_WEI)->getDescPtr()->getShape().getStaticDims().back();
                    matMulAttrs.dynamicQuantizationGroupSize = quantization.groupSize;
                }
                return std::make_shared<DnnlFp8MatMulExecutor>(matMulAttrs, quantization, memory, context);
            })
        OV_CPU_INSTANCE_DNNL(
            "matmul_dnnl",
            ExecutorType::Dnnl,
            OperationType::MatMul,
            // supports
            []([[maybe_unused]] const FCConfig& config) -> bool {
                CPU_DEBUG_CAP_ENABLE(
                    if (getEnvBool("OV_CPU_ENABLE_DNNL_MAMTUL_FOR_FC")) {
                        VERIFY(noSparseDecompression(config), UNSUPPORTED_SPARSE_WEIGHTS);
                        return true;
                    })
                VERIFY(dnnlMatMulSupportedPrecision(config), UNSUPPORTED_SRC_WEI_PRECISIONS);
                VERIFY(noSparseDecompression(config), UNSUPPORTED_SPARSE_WEIGHTS);
                // fp8 decompression uses rank-2 [OC, IC] weights
                if (any_of(weiType(config), f8e4m3, f8e5m2)) {
                    VERIFY(weiRank(config) == 2U, UNSUPPORTED_WEI_RANK);
                    return true;
                }
                VERIFY(weiRank(config) == 3U, UNSUPPORTED_WEI_RANK);
                VERIFY(weiDims(config)[0] > 1, UNSUPPORTED_WEI_RANK);
                return true;
            },
            // createOptimalConfig
            [](const FCConfig& config) -> std::optional<executor::Config<FCAttrs>> {
                return createOptimalConfigCommon(config,
                                                 dnnlMatMulTypeMapping,
                                                 dnnlFCLayoutConfig,
                                                 fcMappingNotation);
            },
            AcceptsAnyShape<FCAttrs>,
            // create
            [](const FCAttrs& attrs,
               const MemoryArgs& memory,
               const ExecutorContext::CPtr& context) -> ExecutorPtr {
                const bool hasBias = !memory.at(ARG_BIAS)->getDesc().empty();
                MatMulAttrs matMulAttrs {
                    false,
                    true,
                    hasBias,
                    attrs.weightsNonTransposed,
                    false,
                    true,
                    true,
                    0,
                    {},
                    attrs.postOps
                };

                return std::make_shared<
                    DnnlExecutor<DnnlMatMulPrimitive, MatMulAttrs, DnnlShapeAgnosticData,
                                 DefaultInstantiator<DnnlMatMulPrimitive, MatMulAttrs, DnnlShapeAgnosticData>>>(
                    matMulAttrs,
                    memory,
                    context,
                    false);
            })
        OV_CPU_INSTANCE_DNNL(
            "fullyconnected_dnnl",
            ExecutorType::Dnnl,
            OperationType::FullyConnected,
            SupportsAnyConfig<FCAttrs>{},
            // createOptimalConfig
            [](const FCConfig& config) -> std::optional<executor::Config<FCAttrs>> {
                return createOptimalConfigCommon(config,
                                                 dnnlFCTypeMapping,
                                                 dnnlFCLayoutConfig,
                                                 fcMappingNotation);
            },
            AcceptsAnyShape<FCAttrs>,
            CreateDnnlDefault<DnnlFCPrimitive, FCAttrs>{false, true}
            )
    };

    return fullyconnectedImplementations;
}
// clang-format on

}  // namespace ov::intel_cpu

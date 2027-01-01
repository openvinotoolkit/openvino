// Copyright (C) 2018-2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "rdft.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <numeric>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/irdft.hpp>
#include <openvino/op/rdft.hpp>
#include <string>
#include <utility>
#include <vector>

#include "common/cpu_memcpy.h"
#include "cpu_parallel.hpp"
#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "graph_context.h"
#include "memory_desc/blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc.h"
#include "node.h"
#include "nodes/kernels/x64/rdft_kernel.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "shape_inference/shape_inference_cpu.hpp"
#include "utils/general_utils.h"

#if defined(OPENVINO_ARCH_X86_64)
#    include <cstdint>

#    include "openvino/core/shape.hpp"
#    include "openvino/reference/irdft.hpp"
#    include "openvino/reference/rdft.hpp"
#endif

#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
#    include "cpu/x64/cpu_isa_traits.hpp"
#    include "openvino/core/parallel.hpp"

using namespace dnnl::impl;
using namespace dnnl::impl::cpu::x64;
#endif

namespace ov::intel_cpu::node {

static constexpr size_t DATA_INDEX = 0;
static constexpr size_t AXES_INDEX = 1;
static constexpr size_t SIGNAL_SIZE_INDEX = 2;
static constexpr double PI = 3.14159265358979323846;

// Real and imaginary parts of exp(2 * PI * i * step / N), or of exp(-2 * PI * i * step / N) for the forward transform,
// for step = 0 ... N - 1. Quarter turns are exact. std::sin(PI) is 1.2e-16 and not 0, and such values leave a rounding
// residue with a random sign in the imaginary part of the Nyquist bin of a real signal, so the phase of that bin would
// jump between PI and -PI.
static std::vector<std::pair<float, float>> dftRoots(size_t N, bool isInverse) {
    static constexpr std::array<std::pair<float, float>, 4> quarterTurns{
        {{1.0F, 0.0F}, {0.0F, 1.0F}, {-1.0F, 0.0F}, {0.0F, -1.0F}}};
    std::vector<std::pair<float, float>> roots(N);
    for (size_t step = 0; step < N; step++) {
        auto& root = roots[isInverse ? step : (N - step) % N];
        if (4 * step % N == 0) {
            root = quarterTurns[4 * step / N];
        } else {
            const double angle = 2 * PI * static_cast<double>(step) / static_cast<double>(N);
            root = {static_cast<float>(std::cos(angle)), static_cast<float>(std::sin(angle))};
        }
    }
    return roots;
}

bool RDFT::isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept {
    try {
        const bool isRDFT = is_type<const ov::op::v9::RDFT>(op);
        const bool isIRDFT = is_type<const ov::op::v9::IRDFT>(op);

        if (!isRDFT && !isIRDFT) {
            errorMessage = "Only opset9 RDFT/IRDFT operation is supported";
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
}

static void normalizeAxes(std::vector<int>& axes, size_t rank) {
    for (auto& axis : axes) {
        if (axis < 0) {
            axis += rank;
        }
    }
}

static std::vector<int> getDefaultSignalSizes(const VectorDims& inputShape,
                                              const std::vector<int>& axes,
                                              bool inverse) {
    std::vector<int> signalSizes;
    signalSizes.reserve(axes.size());

    for (auto axis : axes) {
        if (inputShape[axis] == Shape::UNDEFINED_DIM) {
            return {};
        }
        signalSizes.push_back(inputShape[axis]);
    }
    if (inverse) {
        signalSizes[signalSizes.size() - 1] = 2 * (inputShape[axes.back()] - 1);
    }

    return signalSizes;
}

RDFT::RDFT(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, NgraphShapeInferFactory(op)) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }

    const size_t numInputs = getOriginalInputsNumber();
    CPU_NODE_ASSERT(any_of(numInputs, 2U, 3U), "has invalid number of input/output edges: ", numInputs);

    const auto axesRank = inputShapes[AXES_INDEX].getRank();
    CPU_NODE_ASSERT(axesRank == 1, "has invalid 'axes' input tensor with rank: ", axesRank);

    inverse = ov::is_type<ov::op::v9::IRDFT>(op);

    auto* axesNode = ov::as_type<ov::op::v0::Constant>(op->get_input_node_ptr(1));
    if (axesNode) {
        axes = axesNode->cast_vector<int>();
        isAxesConstant = true;
        auto rank = inputShapes[DATA_INDEX].getRank() - static_cast<size_t>(inverse);
        normalizeAxes(axes, rank);
    }

    if (numInputs > 2) {
        const auto signalSizeRank = inputShapes[SIGNAL_SIZE_INDEX].getRank();
        CPU_NODE_ASSERT(signalSizeRank == 1, "has invalid 'signalSize' input tensor with rank: ", signalSizeRank);
        auto* signalSizesNode = ov::as_type<ov::op::v0::Constant>(op->get_input_node_ptr(2));
        if (!signalSizesNode) {
            return;
        }
        isSignalSizesConstant = true;
        signalSizes = signalSizesNode->cast_vector<int>();
    } else if (isAxesConstant) {
        const auto& inputShape = inputShapes[DATA_INDEX].getDims();
        signalSizes = getDefaultSignalSizes(inputShape, axes, inverse);
    }
}

void RDFT::getSupportedDescriptors() {}

void RDFT::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }

    const auto& dataPrecision = getOriginalInputPrecisionAtPort(DATA_INDEX);
    CPU_NODE_ASSERT(dataPrecision.is_real(), "has unsupported 'data' input precision: ", dataPrecision.get_type_name());

    const auto& axesPrecision = getOriginalInputPrecisionAtPort(AXES_INDEX);
    CPU_NODE_ASSERT(any_of(axesPrecision, ov::element::i32, ov::element::i64),
                    "has unsupported 'axes' input precision: ",
                    axesPrecision.get_type_name());

    if (inputShapes.size() > SIGNAL_SIZE_INDEX) {
        const auto& signalSizePrecision = getOriginalInputPrecisionAtPort(SIGNAL_SIZE_INDEX);
        CPU_NODE_ASSERT(any_of(signalSizePrecision, ov::element::i32, ov::element::i64),
                        "has unsupported 'signalSize' input precision: ",
                        signalSizePrecision.get_type_name());
    }

    std::vector<PortConfigurator> configurators(
        {{LayoutType::ncsp, ov::element::f32}, {LayoutType::ncsp, ov::element::i32}});
    if (inputShapes.size() > SIGNAL_SIZE_INDEX) {
        configurators.emplace_back(LayoutType::ncsp, ov::element::i32);
    }

    addSupportedPrimDesc(configurators, {{LayoutType::ncsp, ov::element::f32}}, impl_desc_type::ref_any);
}

void RDFT::execute([[maybe_unused]] const dnnl::stream& strm) {
    const auto& inputMem = getParentEdgeAt(DATA_INDEX)->getMemory();
    const auto& outputMem = getChildEdgeAt(0)->getMemory();
    const auto& inputShape = inputMem.getStaticDims();
    const auto& outputShape = outputMem.getStaticDims();

    auto* inputPtr = inputMem.getDataAs<float>();
    auto* outputPtr = outputMem.getDataAs<float>();

#if defined(OPENVINO_ARCH_X86_64)
    if (!mayiuse(cpu::x64::avx2)) {
        const std::vector<float> inputData(inputPtr, inputPtr + ov::shape_size(inputShape));
        const std::vector<int64_t> referenceAxes(axes.begin(), axes.end());
        auto fftShape = outputShape;
        if (inverse) {
            fftShape.push_back(2);
            ov::reference::irdft(inputData,
                                 inputShape,
                                 referenceAxes,
                                 outputPtr,
                                 fftShape,
                                 outputShape,
                                 outputShape[axes.back()]);
        } else {
            fftShape[axes.back()] = signalSizes.back() == -1 ? inputShape[axes.back()] : signalSizes.back();
            ov::reference::rdft(inputData, inputShape, referenceAxes, fftShape, outputPtr);
        }
        return;
    }
#endif

    auto rank = inputShape.size() - static_cast<size_t>(inverse);

    const auto& inputStrides = inputMem.getDescWithType<BlockedMemoryDesc>()->getStrides();
    const auto& outputStrides = outputMem.getDescWithType<BlockedMemoryDesc>()->getStrides();

    executor->execute(inputPtr,
                      outputPtr,
                      twiddles,
                      rank,
                      axes,
                      signalSizes,
                      inputShape,
                      outputShape,
                      inputStrides,
                      outputStrides,
                      context->getCpuParallel());
}

void RDFT::executeDynamicImpl(const dnnl::stream& strm) {
    execute(strm);
}

bool RDFT::created() const {
    return getType() == Type::RDFT;
}

void RDFT::prepareParams() {
    if (axesChanged()) {
        const auto& axesMem = getSrcMemoryAtPort(AXES_INDEX);
        auto newAxesSize = axesMem->getStaticDims()[0];
        if (axes.size() != newAxesSize) {
            axes.resize(newAxesSize);
        }
        const auto* axesPtr = axesMem->getDataAs<const int>();
        auto inputRank = inputShapes[DATA_INDEX].getRank() - static_cast<size_t>(inverse);
        for (size_t i = 0; i < axes.size(); i++) {
            axes[i] = axesPtr[i] < 0 ? axesPtr[i] + inputRank : axesPtr[i];
        }
    }
    if (signalSizesChanged()) {
        if (getOriginalInputsNumber() <= SIGNAL_SIZE_INDEX) {
            if (signalSizes.size() != axes.size()) {
                signalSizes.resize(axes.size());
            }
            const auto& inputShape = getParentEdgeAt(DATA_INDEX)->getMemory().getStaticDims();
            for (size_t i = 0; i < axes.size() - 1; i++) {
                signalSizes[i] = inputShape[axes[i]];
            }
            if (inverse) {
                signalSizes.back() = 2 * (inputShape[axes.back()] - 1);
            } else {
                signalSizes.back() = inputShape[axes.back()];
            }
        } else {
            const auto& signalSizesMem = getSrcMemoryAtPort(SIGNAL_SIZE_INDEX);
            auto newSize = signalSizesMem->getStaticDims()[0];
            if (signalSizes.size() != newSize) {
                signalSizes.resize(newSize);
            }
            const auto& signalSizesPtr = signalSizesMem->getDataAs<const int>();
            for (size_t i = 0; i < newSize; i++) {
                signalSizes[i] = signalSizesPtr[i];
            }
        }
    }

#if defined(OPENVINO_ARCH_X86_64)
    if (!mayiuse(cpu::x64::avx2)) {
        return;
    }
#endif
    const auto& outputShape = getChildEdgeAt(0)->getMemory().getStaticDims();
    twiddles = executor->generateTwiddles(signalSizes, outputShape, axes, context->getCpuParallel());
}

bool RDFT::axesChanged() const {
    if (isAxesConstant) {
        return false;
    }
    const auto& axesMem = getSrcMemoryAtPort(AXES_INDEX);
    if (axes.size() != axesMem->getStaticDims()[0]) {
        return true;
    }
    const auto* axesPtr = axesMem->getDataAs<const int>();
    auto inputRank = inputShapes[DATA_INDEX].getRank() - static_cast<size_t>(inverse);
    for (size_t i = 0; i < axes.size(); i++) {
        auto newAxis = axesPtr[i] < 0 ? axesPtr[i] + inputRank : axesPtr[i];
        if (static_cast<size_t>(axes[i]) != newAxis) {
            return true;
        }
    }
    return false;
}

bool RDFT::signalSizesChanged() const {
    if (isSignalSizesConstant) {
        return false;
    }
    // signal sizes must have been changed if axes rank changed
    if (signalSizes.size() != axes.size()) {
        return true;
    }

    if (getOriginalInputsNumber() <= SIGNAL_SIZE_INDEX) {
        const auto& inputShape = getParentEdgeAt(DATA_INDEX)->getMemory().getStaticDims();
        for (size_t i = 0; i < axes.size() - 1; i++) {
            if (static_cast<size_t>(signalSizes[i]) != inputShape[axes[i]]) {
                return true;
            }
        }
        return inverse ? static_cast<size_t>(signalSizes.back()) != 2 * (inputShape[axes.back()] - 1)
                       : static_cast<size_t>(signalSizes.back()) != inputShape[axes.back()];
    }
    const auto& signalSizesMem = getSrcMemoryAtPort(SIGNAL_SIZE_INDEX);
    auto newSize = signalSizesMem->getStaticDims()[0];
    if (signalSizes.size() != newSize || signalSizes.size() != axes.size()) {
        return true;
    }
    const auto& signalSizesPtr = signalSizesMem->getDataAs<const int>();
    for (size_t i = 0; i < newSize; i++) {
        if (signalSizesPtr[i] != signalSizes[i]) {
            return true;
        }
    }
    return false;
}

bool RDFT::needShapeInfer() const {
    return Node::needShapeInfer() || axesChanged() || signalSizesChanged();
}

bool RDFT::needPrepareParams() const {
    return axesChanged() || signalSizesChanged() || twiddles.empty();
}

static void adjustInputSize(VectorDims& inputShape,
                            std::vector<int>& signalSizes,
                            const std::vector<int>& axes,
                            bool isInverse) {
    for (size_t i = 0; i < axes.size(); i++) {
        auto axis = axes[i];
        size_t inputSize = inputShape[axis];
        size_t signalSize = signalSizes[i];
        if (signalSize <= inputSize) {
            inputShape[axis] = signalSize;
        } else {
            OPENVINO_ASSERT(isInverse, "Signal size greater than input size is not supported yet");
        }
    }
    if (isInverse) {
        inputShape[axes.back()] = std::min<size_t>(inputShape[axes.back()], signalSizes.back() / 2 + 1);
    }
}

void RDFTExecutor::execute(float* inputPtr,
                           float* outputPtr,
                           const std::vector<std::vector<float>>& twiddles,
                           size_t rank,
                           const std::vector<int>& axes,
                           std::vector<int> signalSizes,
                           VectorDims inputShape,
                           const VectorDims& outputShape,
                           const VectorDims& inputStrides,
                           const VectorDims& outputStrides,
                           const CpuParallelPtr& cpuParallel) {
    adjustInputSize(inputShape, signalSizes, axes, isInverse);

    if (rank == 1) {
        const auto* twiddlesPtr = twiddles[0].data();
        dftCommon(inputPtr,
                  twiddlesPtr,
                  outputPtr,
                  inputShape[0],
                  signalSizes[0],
                  outputShape[0],
                  isInverse ? complex_to_real : real_to_complex,
                  canUseFFT(signalSizes[0]),
                  false,
                  cpuParallel);
    } else {
        if (!isInverse) {
            rdftNd(inputPtr,
                   outputPtr,
                   twiddles,
                   axes,
                   signalSizes,
                   inputShape,
                   inputStrides,
                   outputShape,
                   outputStrides,
                   cpuParallel);
        } else {
            irdftNd(inputPtr,
                    outputPtr,
                    twiddles,
                    axes,
                    signalSizes,
                    inputShape,
                    inputStrides,
                    outputShape,
                    outputStrides,
                    cpuParallel);
        }
    }
}

static void coordsFromIndex(size_t index,
                            std::vector<size_t>& coords,
                            const std::vector<size_t>& shape,
                            int excludeAxis) {
    for (size_t i = coords.size(); i > 0; i--) {
        if (static_cast<size_t>(excludeAxis) == i - 1) {
            coords[i - 1] = 0;
            continue;
        }
        coords[i - 1] = index % shape[i - 1];
        index /= shape[i - 1];
    }
}

static size_t getOffset(const std::vector<size_t>& coords, const std::vector<size_t>& strides) {
    size_t offset = 0;
    for (size_t i = 0; i < coords.size(); ++i) {
        offset += coords[i] * strides[i];
    }
    return offset;
}

static void gatherReal(float* output,
                       const float* input,
                       size_t axis,
                       const std::vector<size_t>& coords,
                       size_t size,
                       const std::vector<size_t>& strides) {
    size_t inputOffset = getOffset(coords, strides);

    for (size_t i = 0; i < size; i++) {
        output[i] = input[inputOffset];
        inputOffset += strides[axis];
    }
}

static void gatherComplex(float* output,
                          const float* input,
                          size_t axis,
                          const std::vector<size_t>& coords,
                          size_t size,
                          const std::vector<size_t>& strides) {
    size_t inputOffset = getOffset(coords, strides);

    for (size_t i = 0; i < 2 * size; i += 2) {
        output[i] = input[inputOffset];
        output[i + 1] = input[inputOffset + 1];
        inputOffset += strides[axis];
    }
}

static void scatterReal(float* output,
                        const float* input,
                        size_t axis,
                        const std::vector<size_t>& coords,
                        size_t size,
                        const std::vector<size_t>& strides) {
    size_t offset = getOffset(coords, strides);

    for (size_t i = 0; i < size; i++) {
        output[offset] = input[i];
        offset += strides[axis];
    }
}

static void scatterComplex(float* output,
                           const float* input,
                           size_t axis,
                           const std::vector<size_t>& coords,
                           size_t size,
                           const std::vector<size_t>& strides) {
    size_t offset = getOffset(coords, strides);

    for (size_t i = 0; i < 2 * size; i += 2) {
        output[offset] = input[i];
        output[offset + 1] = input[i + 1];
        offset += strides[axis];
    }
}

static bool isPowerOfTwo(size_t n) {
    return (n != 0) && (n & (n - 1)) == 0;
}

bool RDFTExecutor::canUseFFT(size_t dim) {
    return isPowerOfTwo(dim) && dim > 1;
}

static void fftCopyInverseInputData(float* dst,
                                    float* src,
                                    size_t inputSize,
                                    size_t signalSize,
                                    bool parallelize,
                                    const CpuParallelPtr& cpuParallel) {
    const size_t hermitianInputSize = signalSize / 2 + 1;

    // Missing Hermitian bins must be treated as zero, while the mirrored conjugate bins must
    // still be reconstructed to satisfy the full-spectrum inverse transform.
    if (inputSize < hermitianInputSize) {
        std::fill_n(dst, 2 * signalSize, 0.0F);
        cpu_memcpy(dst, src, inputSize * complex_type_size<float>());
        for (size_t i = 1; i < inputSize; ++i) {
            const size_t mirroredIndex = signalSize - i;
            dst[2 * mirroredIndex] = dst[2 * i];
            dst[2 * mirroredIndex + 1] = -dst[2 * i + 1];
        }
        return;
    }

    if (!parallelize) {
        cpu_memcpy(dst, src, inputSize * complex_type_size<float>());
        src = src + 2 * inputSize - 4;
        for (size_t i = inputSize; i < signalSize; i++, src -= 2) {
            dst[2 * i] = src[0];
            dst[2 * i + 1] = -src[1];
        }
    } else {
        cpuParallel->parallel_for(signalSize, [&](size_t i) {
            if (i < inputSize) {
                dst[2 * i] = src[2 * i];
                dst[2 * i + 1] = src[2 * i + 1];
            } else {
                size_t src_idx = 2 * inputSize - 2 - i;
                dst[2 * i] = src[2 * src_idx];
                dst[2 * i + 1] = -src[2 * src_idx + 1];
            }
        });
    }
}

static void fftCopyRealInputData(float* dst,
                                 const float* src,
                                 size_t inputSize,
                                 bool parallelize,
                                 const CpuParallelPtr& cpuParallel) {
    if (!parallelize) {
        for (size_t i = 0; i < inputSize; i++) {
            dst[2 * i] = src[i];
            dst[2 * i + 1] = 0;
        }
    } else {
        cpuParallel->parallel_for(inputSize, [&](size_t i) {
            dst[2 * i] = src[i];
            dst[2 * i + 1] = 0;
        });
    }
}

static void fftCopyInverseRealOutput(float* dst,
                                     const float* src,
                                     size_t signalSize,
                                     bool parallelize,
                                     const CpuParallelPtr& cpuParallel) {
    if (!parallelize) {
        for (size_t i = 0; i < signalSize; i++) {
            dst[i] = src[2 * i];
        }
    } else {
        cpuParallel->parallel_for(signalSize, [&](size_t i) {
            dst[i] = src[2 * i];
        });
    }
}

void RDFTExecutor::fft(float* input,
                       const float* twiddlesPtr,
                       float* output,
                       size_t inputSize,
                       size_t signalSize,
                       size_t outputSize,
                       enum dft_type type,
                       bool parallelize,
                       const CpuParallelPtr& cpuParallel) {
    std::vector<float> scratchSpace(4 * signalSize, 0);

    float* inputPtr = input;
    float* outputPtr = &scratchSpace[2 * signalSize];

    if (inputSize < signalSize || type == real_to_complex) {
        if (isInverse) {
            if (type == complex_to_real) {
                fftCopyInverseInputData(scratchSpace.data(), input, inputSize, signalSize, parallelize, cpuParallel);
            } else {
                cpu_memcpy(scratchSpace.data(), input, inputSize * complex_type_size<float>());
            }
        } else if (type == real_to_complex) {
            fftCopyRealInputData(scratchSpace.data(), input, inputSize, parallelize, cpuParallel);
        }
        inputPtr = scratchSpace.data();
    }

    size_t numBlocks = 0;
    size_t blockSize = 0;

    auto blockIteration = [&](size_t block) {
        size_t inputOffset = block * blockSize;
        size_t outputOffset = block * blockSize / 2;
        float cos = twiddlesPtr[2 * block];
        float sin = twiddlesPtr[2 * block + 1];
        if (isInverse) {
            sin = -sin;
        }
        for (size_t pair = 0; pair < blockSize / 2; pair++) {
            float evenReal = inputPtr[2 * (inputOffset + pair)];
            float evenImag = inputPtr[2 * (inputOffset + pair) + 1];
            float oddReal = inputPtr[2 * (inputOffset + blockSize / 2 + pair)];
            float oddImag = inputPtr[2 * (inputOffset + blockSize / 2 + pair) + 1];
            outputPtr[2 * (outputOffset + pair)] = evenReal + cos * oddReal - sin * oddImag;
            outputPtr[2 * (outputOffset + pair) + 1] = evenImag + cos * oddImag + sin * oddReal;
            outputPtr[2 * (outputOffset + signalSize / 2 + pair)] = evenReal - cos * oddReal + sin * oddImag;
            outputPtr[2 * (outputOffset + signalSize / 2 + pair) + 1] = evenImag - cos * oddImag - sin * oddReal;
            if (isInverse && numBlocks == signalSize / 2) {
                outputPtr[2 * (outputOffset + pair)] /= signalSize;
                outputPtr[2 * (outputOffset + pair) + 1] /= signalSize;
                outputPtr[2 * (outputOffset + signalSize / 2 + pair)] /= signalSize;
                outputPtr[2 * (outputOffset + signalSize / 2 + pair) + 1] /= signalSize;
            }
        }
    };

    for (numBlocks = 1; numBlocks < signalSize; numBlocks *= 2) {
        blockSize = signalSize / numBlocks;
        if (numBlocks == signalSize / 2 && outputSize == signalSize && type != complex_to_real) {
            outputPtr = output;
        }
        if (parallelize) {
            cpuParallel->parallel_for(numBlocks, blockIteration);
        } else {
            for (size_t block = 0; block < numBlocks; block++) {
                blockIteration(block);
            }
        }
        twiddlesPtr += numBlocks * 2;
        if (numBlocks == 1 && inputPtr == input) {
            inputPtr = scratchSpace.data();
        }
        std::swap(inputPtr, outputPtr);
    }

    if (type == complex_to_real) {
        fftCopyInverseRealOutput(output, inputPtr, signalSize, parallelize, cpuParallel);
    } else if (outputSize != signalSize) {
        cpu_memcpy(output, inputPtr, outputSize * complex_type_size<float>());
    }
}

void RDFTExecutor::dftCommon(float* inputPtr,
                             const float* twiddlesPtr,
                             float* outputPtr,
                             size_t inputSize,
                             size_t signalSize,
                             size_t outputSize,
                             enum dft_type type,
                             bool useFFT,
                             bool parallelize,
                             const CpuParallelPtr& cpuParallel) {
    if (useFFT) {
        fft(inputPtr, twiddlesPtr, outputPtr, inputSize, signalSize, outputSize, type, parallelize, cpuParallel);
    } else {
        dft(inputPtr, twiddlesPtr, outputPtr, inputSize, signalSize, outputSize, type, parallelize, cpuParallel);
    }
}

void RDFTExecutor::dftOnAxis(enum dft_type type,
                             float* inputPtr,
                             float* outputPtr,
                             const float* twiddlesPtr,
                             int axis,
                             size_t signalSize,
                             const VectorDims& inputShape,
                             const VectorDims& inputStrides,
                             const VectorDims& outputShape,
                             const VectorDims& outputStrides,
                             const std::vector<size_t>& iterationRange,
                             const CpuParallelPtr& cpuParallel) {
    size_t inputSize = inputShape[axis];
    size_t outputSize = outputShape[axis];

    void (*gather)(float* output,
                   const float* input,
                   size_t axis,
                   const std::vector<size_t>& coords,
                   size_t size,
                   const std::vector<size_t>& strides) = nullptr;
    void (*scatter)(float* output,
                    const float* input,
                    size_t axis,
                    const std::vector<size_t>& coords,
                    size_t size,
                    const std::vector<size_t>& strides) = nullptr;

    size_t gatherSize = 0;
    size_t scatterSize = 0;

    switch (type) {
    case real_to_complex:
        scatter = scatterComplex;
        gather = gatherReal;
        gatherSize = inputSize;
        scatterSize = outputSize * 2;
        break;
    case complex_to_complex:
        gather = gatherComplex;
        scatter = scatterComplex;
        gatherSize = inputSize * 2;
        scatterSize = outputSize * 2;
        break;
    case complex_to_real:
        gather = gatherComplex;
        scatter = scatterReal;
        gatherSize = inputSize * 2;
        scatterSize = outputSize;
        break;
    }

    bool useFFT = canUseFFT(signalSize);

    size_t totalWorkSize =
        std::accumulate(iterationRange.begin(), iterationRange.end(), size_t{1}, std::multiplies<>()) /
        iterationRange[axis];
    bool parallelizeOuterAxes = totalWorkSize > signalSize;

    if (parallelizeOuterAxes) {
        cpuParallel->parallel_for(totalWorkSize, [&](size_t i) {
            std::vector<size_t> coords(iterationRange.size(), 0);
            std::vector<float> gatherScatterBuffer(gatherSize + scatterSize);
            float* gatherBuffer = gatherScatterBuffer.data();
            float* scatterBuffer = &gatherScatterBuffer[gatherSize];
            coordsFromIndex(i, coords, iterationRange, axis);
            gather(gatherBuffer, inputPtr, axis, coords, inputSize, inputStrides);
            dftCommon(gatherBuffer,
                      twiddlesPtr,
                      scatterBuffer,
                      inputSize,
                      signalSize,
                      outputSize,
                      type,
                      useFFT,
                      !parallelizeOuterAxes,
                      cpuParallel);
            scatter(outputPtr, scatterBuffer, axis, coords, outputSize, outputStrides);
        });
    } else {
        std::vector<size_t> coords(iterationRange.size(), 0);
        std::vector<float> gatherScatterBuffer(gatherSize + scatterSize);
        float* gatherBuffer = gatherScatterBuffer.data();
        float* scatterBuffer = &gatherScatterBuffer[gatherSize];
        for (size_t i = 0; i < totalWorkSize; i++) {
            coordsFromIndex(i, coords, iterationRange, axis);
            gather(gatherBuffer, inputPtr, axis, coords, inputSize, inputStrides);
            dftCommon(gatherBuffer,
                      twiddlesPtr,
                      scatterBuffer,
                      inputSize,
                      signalSize,
                      outputSize,
                      type,
                      useFFT,
                      !parallelizeOuterAxes,
                      cpuParallel);
            scatter(outputPtr, scatterBuffer, axis, coords, outputSize, outputStrides);
        }
    }
}

// N-dimensional real DFT
void RDFTExecutor::rdftNd(float* inputPtr,
                          float* outputPtr,
                          const std::vector<std::vector<float>>& twiddles,
                          const std::vector<int>& axes,
                          const std::vector<int>& signalSizes,
                          const VectorDims& inputShape,
                          const VectorDims& inputStrides,
                          const VectorDims& outputShape,
                          const VectorDims& outputStrides,
                          const CpuParallelPtr& cpuParallel) {
    const std::vector<size_t> iterationRange(outputShape.begin(), outputShape.end() - 1);

    dftOnAxis(real_to_complex,
              inputPtr,
              outputPtr,
              twiddles.back().data(),
              axes.back(),
              signalSizes.back(),
              inputShape,
              inputStrides,
              outputShape,
              outputStrides,
              iterationRange,
              cpuParallel);
    inputPtr = outputPtr;

    for (size_t i = 0; i < axes.size() - 1; i++) {
        auto axis = axes[i];
        dftOnAxis(complex_to_complex,
                  inputPtr,
                  outputPtr,
                  twiddles[i].data(),
                  axis,
                  signalSizes[i],
                  outputShape,
                  outputStrides,
                  outputShape,
                  outputStrides,
                  iterationRange,
                  cpuParallel);
    }
}

// N-dimensional real inverse DFT
void RDFTExecutor::irdftNd(float* inputPtr,
                           float* outputPtr,
                           const std::vector<std::vector<float>>& twiddles,
                           const std::vector<int>& axes,
                           const std::vector<int>& signalSizes,
                           const VectorDims& inputShape,
                           const VectorDims& originalInputStrides,
                           const VectorDims& outputShape,
                           const VectorDims& outputStrides,
                           const CpuParallelPtr& cpuParallel) {
    const std::vector<size_t> iterationRange(inputShape.begin(), inputShape.end() - 1);

    if (axes.size() == 1) {
        dftOnAxis(complex_to_real,
                  inputPtr,
                  outputPtr,
                  twiddles[0].data(),
                  axes[0],
                  signalSizes[0],
                  inputShape,
                  originalInputStrides,
                  outputShape,
                  outputStrides,
                  iterationRange,
                  cpuParallel);
        return;
    }

    VectorDims currentShape(inputShape);
    VectorDims currentStrides(originalInputStrides);
    std::vector<float> currentBuffer;
    std::vector<float> nextBuffer;
    for (size_t i = 0; i < axes.size() - 1; i++) {
        auto axis = axes[i];
        const std::vector<size_t> currentRange(currentShape.begin(), currentShape.end() - 1);
        if (i > 0 && currentShape[axis] == static_cast<size_t>(signalSizes[i])) {
            // dftOnAxis gathers each complete, independent line before scattering its result.
            dftOnAxis(complex_to_complex,
                      inputPtr,
                      inputPtr,
                      twiddles[i].data(),
                      axis,
                      signalSizes[i],
                      currentShape,
                      currentStrides,
                      currentShape,
                      currentStrides,
                      currentRange,
                      cpuParallel);
            continue;
        }
        VectorDims nextShape(currentShape);
        nextShape[axis] = signalSizes[i];
        VectorDims nextStrides(nextShape.size(), 1);
        for (size_t j = nextStrides.size() - 1; j > 0; --j) {
            nextStrides[j - 1] = nextStrides[j] * nextShape[j];
        }
        nextBuffer.resize(std::accumulate(nextShape.begin(), nextShape.end(), size_t{1}, std::multiplies<>()));
        dftOnAxis(complex_to_complex,
                  inputPtr,
                  nextBuffer.data(),
                  twiddles[i].data(),
                  axis,
                  signalSizes[i],
                  currentShape,
                  currentStrides,
                  nextShape,
                  nextStrides,
                  currentRange,
                  cpuParallel);
        currentBuffer.swap(nextBuffer);
        inputPtr = currentBuffer.data();
        currentShape = std::move(nextShape);
        currentStrides = std::move(nextStrides);
    }
    const std::vector<size_t> finalRange(currentShape.begin(), currentShape.end() - 1);
    dftOnAxis(complex_to_real,
              inputPtr,
              outputPtr,
              twiddles.back().data(),
              axes.back(),
              signalSizes.back(),
              currentShape,
              currentStrides,
              outputShape,
              outputStrides,
              finalRange,
              cpuParallel);
}

std::vector<float> RDFTExecutor::generateTwiddlesFFT(size_t N) {
    std::vector<float> twiddles;
    for (size_t numBlocks = 1; numBlocks < N; numBlocks *= 2) {
        for (size_t block = 0; block < numBlocks; block++) {
            double angle = 2 * PI * block / (numBlocks * 2);
            twiddles.push_back(static_cast<float>(std::cos(angle)));
            twiddles.push_back(static_cast<float>(-std::sin(angle)));
        }
    }
    return twiddles;
}

std::vector<float> RDFTExecutor::generateTwiddlesCommon(size_t signalSize,
                                                        size_t outputSize,
                                                        enum dft_type type,
                                                        bool useFFT,
                                                        const CpuParallelPtr& cpuParallel) {
    if (useFFT) {
        return generateTwiddlesFFT(signalSize);
    }
    return generateTwiddlesDFT(signalSize, outputSize, cpuParallel, type);
}

std::vector<std::vector<float>> RDFTExecutor::generateTwiddles(const std::vector<int>& signalSizes,
                                                               const std::vector<size_t>& outputShape,
                                                               const std::vector<int>& axes,
                                                               const CpuParallelPtr& cpuParallel) {
    std::vector<std::vector<float>> twiddles;
    twiddles.reserve(axes.size());
    for (size_t i = 0; i < axes.size(); i++) {
        auto axis = axes[i];
        size_t N = signalSizes[i];
        size_t K = outputShape[axis];
        auto type = complex_to_complex;
        if (i == axes.size() - 1) {
            type = isInverse ? complex_to_real : real_to_complex;
        }
        twiddles.push_back(generateTwiddlesCommon(N, K, type, canUseFFT(N), cpuParallel));
    }
    return twiddles;
}
#if defined(OPENVINO_ARCH_X86_64)
struct RDFTJitExecutor : public RDFTExecutor {
    RDFTJitExecutor(bool inverse, NodeDesc* primDesc) : RDFTExecutor(inverse) {
        enum dft_type rdftType = isInverse ? complex_to_real : real_to_complex;
        if (mayiuse(cpu::x64::avx512_core)) {
            rdftKernel = std::make_unique<jit_dft_kernel_f32<cpu::x64::avx512_core>>(isInverse, rdftType);
            dftKernel = std::make_unique<jit_dft_kernel_f32<cpu::x64::avx512_core>>(isInverse, complex_to_complex);
            vlen = cpu_isa_traits_t<cpu::x64::avx512_core>::vlen;
            if (primDesc) {
                primDesc->setImplementationType(jit_avx512);
            }
        } else if (mayiuse(cpu::x64::avx2)) {
            rdftKernel = std::make_unique<jit_dft_kernel_f32<cpu::x64::avx2>>(isInverse, rdftType);
            dftKernel = std::make_unique<jit_dft_kernel_f32<cpu::x64::avx2>>(isInverse, complex_to_complex);
            vlen = cpu_isa_traits_t<cpu::x64::avx2>::vlen;
            if (primDesc) {
                primDesc->setImplementationType(jit_avx2);
            }
        } else {
            OPENVINO_THROW("Can't create RDFT kernel");
        }

        if (rdftKernel) {
            rdftKernel->create_ker();
        }
        if (dftKernel) {
            dftKernel->create_ker();
        }
    }

    std::vector<float> generateTwiddlesDFT(size_t inputSize,
                                           size_t outputSize,
                                           const CpuParallelPtr& cpuParallel,
                                           enum dft_type type) override {
        std::vector<float> twiddles(inputSize * outputSize * 2);
        const auto roots = dftRoots(inputSize, isInverse);
        int simdSize = vlen / sizeof(float);
        if (type == real_to_complex) {
            simdSize /= 2;  // there are two floats per one complex element in the output
        }

        cpuParallel->parallel_for2d(outputSize / simdSize, inputSize, [&](size_t K, size_t n) {
            if (type == real_to_complex) {
                for (int k = 0; k < simdSize; k++) {
                    const auto& [re, im] = roots[(K * simdSize + k) * n % inputSize];
                    twiddles[((K * inputSize + n) * simdSize + k) * 2] = re;
                    twiddles[((K * inputSize + n) * simdSize + k) * 2 + 1] = im;
                }
            } else if (any_of(type, complex_to_real, complex_to_complex)) {
                for (int k = 0; k < simdSize; k++) {
                    const auto& [re, im] = roots[(K * simdSize + k) * n % inputSize];
                    twiddles[(K * inputSize + n) * 2 * simdSize + k] = re;
                    twiddles[((K * inputSize + n) * 2 + 1) * simdSize + k] = im;
                }
            }
        });
        if ((outputSize % simdSize) != 0) {
            size_t start = (outputSize / simdSize) * simdSize;
            cpuParallel->parallel_for2d(outputSize - start, inputSize, [&](size_t k, size_t n) {
                k += start;
                const auto& [re, im] = roots[k * n % inputSize];
                twiddles[2 * (k * inputSize + n)] = re;
                twiddles[2 * (k * inputSize + n) + 1] = im;
            });
        }
        return twiddles;
    }

    void dft(float* inputPtr,
             const float* twiddlesPtr,
             float* outputPtr,
             size_t inputSize,
             size_t signalSize,
             size_t outputSize,
             enum dft_type type,
             bool parallelize,
             [[maybe_unused]] const CpuParallelPtr& cpuParallel) override {
        std::vector<float> paddedInput;
        if (isInverse && type == complex_to_complex && inputSize < signalSize) {
            paddedInput.resize(2 * signalSize, 0.0F);
            std::copy_n(inputPtr, 2 * inputSize, paddedInput.data());
            inputPtr = paddedInput.data();
            inputSize = signalSize;
        } else if (type == complex_to_real && inputSize < signalSize / 2 + 1) {
            // The JIT mirrors bins from the end of the Hermitian half-spectrum.
            // Pad missing bins so its reverse traversal stays within the input.
            paddedInput.resize(2 * (signalSize / 2 + 1), 0.0F);
            std::copy_n(inputPtr, 2 * inputSize, paddedInput.data());
            inputPtr = paddedInput.data();
            inputSize = signalSize / 2 + 1;
        }

        jit_dft_kernel* kernel = type == complex_to_complex ? dftKernel.get() : rdftKernel.get();
        if (parallelize) {
            const int cachelineSize = 64;
            const size_t alignment = 4 * cachelineSize / sizeof(float);
            const size_t numBlocks = (outputSize + alignment - 1) / alignment;
            const auto numThreads = std::min(numBlocks, static_cast<size_t>(parallel_get_max_threads()));
            parallel_nt(static_cast<int>(numThreads), [&](size_t i, size_t nthr) {
                const size_t blocksPerThread = (numBlocks + nthr - 1) / nthr;
                const size_t blockSize = blocksPerThread * alignment;
                const size_t start = i * blockSize;
                if (start >= outputSize) {
                    return;
                }
                jit_dft_args args{};
                args.input = inputPtr, args.twiddles = twiddlesPtr, args.output = outputPtr,
                args.input_size = inputSize, args.signal_size = signalSize, args.output_start = start,
                args.output_end = std::min(outputSize - start, blockSize), (*kernel)(&args);
            });
        } else {
            jit_dft_args args{};
            args.input = inputPtr, args.twiddles = twiddlesPtr, args.output = outputPtr, args.input_size = inputSize,
            args.signal_size = signalSize, args.output_start = 0, args.output_end = outputSize, (*kernel)(&args);
        }
    }

    std::unique_ptr<jit_dft_kernel> rdftKernel = nullptr;
    std::unique_ptr<jit_dft_kernel> dftKernel = nullptr;

    int vlen;
};
#endif

struct RDFTRefExecutor : public RDFTExecutor {
    explicit RDFTRefExecutor(bool inverse) : RDFTExecutor(inverse) {}

private:
    std::vector<float> generateTwiddlesDFT(size_t inputSize,
                                           size_t outputSize,
                                           const CpuParallelPtr& cpuParallel,
                                           [[maybe_unused]] enum dft_type type) override {
        std::vector<float> twiddles(inputSize * outputSize * 2);
        const auto roots = dftRoots(inputSize, isInverse);
        cpuParallel->parallel_for2d(outputSize, inputSize, [&](size_t k, size_t n) {
            const auto& [re, im] = roots[k * n % inputSize];
            twiddles[(k * inputSize + n) * 2] = re;
            twiddles[(k * inputSize + n) * 2 + 1] = im;
        });
        return twiddles;
    }

    void static dftRealToComplex(const float* inputPtr,
                                 const float* twiddlesPtr,
                                 float* outputPtr,
                                 size_t inputSize,
                                 size_t outputSize,
                                 bool parallelize,
                                 const CpuParallelPtr& cpuParallel) {
        auto dftIteration = [&](size_t k) {
            float real = 0;
            float imag = 0;
            for (size_t n = 0; n < inputSize; n++) {
                float cos = twiddlesPtr[2 * (k * inputSize + n)];
                float sin = twiddlesPtr[2 * (k * inputSize + n) + 1];
                real += inputPtr[n] * cos;
                imag += inputPtr[n] * sin;
            }
            outputPtr[2 * k] = real;
            outputPtr[2 * k + 1] = imag;
        };
        if (parallelize) {
            cpuParallel->parallel_for(outputSize, dftIteration);
        } else {
            for (size_t k = 0; k < outputSize; k++) {
                dftIteration(k);
            }
        }
    }

    void dftComplexToComplex(const float* inputPtr,
                             const float* twiddlesPtr,
                             float* outputPtr,
                             size_t inputSize,
                             [[maybe_unused]] size_t signalSize,
                             size_t outputSize,
                             bool parallelize,
                             const CpuParallelPtr& cpuParallel) {
        auto dftIteration = [&](size_t k) {
            float real = 0;
            float imag = 0;
            for (size_t n = 0; n < inputSize; n++) {
                float cos = twiddlesPtr[2 * (k * outputSize + n)];
                float sin = twiddlesPtr[2 * (k * outputSize + n) + 1];
                float inputReal = inputPtr[2 * n];
                float inputImag = inputPtr[2 * n + 1];
                real += inputReal * cos - inputImag * sin;
                imag += inputImag * cos + inputReal * sin;
            }
            if (isInverse) {
                real /= outputSize;
                imag /= outputSize;
            }
            outputPtr[2 * k] = real;
            outputPtr[2 * k + 1] = imag;
        };
        if (parallelize) {
            cpuParallel->parallel_for(outputSize, dftIteration);
        } else {
            for (size_t k = 0; k < outputSize; k++) {
                dftIteration(k);
            }
        }
    }

    void dftComplexToReal(const float* inputPtr,
                          const float* twiddlesPtr,
                          float* outputPtr,
                          size_t inputSize,
                          size_t signalSize,
                          size_t outputSize,
                          bool parallelize,
                          const CpuParallelPtr& cpuParallel) {
        auto dftIteration = [&](size_t k) {
            float real = 0;
            for (size_t n = 0; n < inputSize; n++) {
                float cos = twiddlesPtr[2 * (k * outputSize + n)];
                float sin = twiddlesPtr[2 * (k * outputSize + n) + 1];
                float inputReal = inputPtr[2 * n];
                float inputImag = inputPtr[2 * n + 1];
                real += inputReal * cos - inputImag * sin;
            }
            if (isInverse) {
                for (size_t n = inputSize; n < signalSize; n++) {
                    const size_t mirror = signalSize - n;
                    if (mirror < inputSize) {
                        float cos = twiddlesPtr[2 * (k * outputSize + n)];
                        float sin = twiddlesPtr[2 * (k * outputSize + n) + 1];
                        float inputReal = inputPtr[2 * mirror];
                        float inputImag = inputPtr[2 * mirror + 1];
                        real += inputReal * cos + inputImag * sin;
                    }
                }
                real /= outputSize;
            }
            outputPtr[k] = real;
        };
        if (parallelize) {
            cpuParallel->parallel_for(outputSize, dftIteration);
        } else {
            for (size_t k = 0; k < outputSize; k++) {
                dftIteration(k);
            }
        }
    }

    void dft(float* inputPtr,
             const float* twiddlesPtr,
             float* outputPtr,
             size_t inputSize,
             size_t signalSize,
             size_t outputSize,
             enum dft_type type,
             bool parallelize,
             const CpuParallelPtr& cpuParallel) override {
        if (type == real_to_complex) {
            dftRealToComplex(inputPtr, twiddlesPtr, outputPtr, inputSize, outputSize, parallelize, cpuParallel);
        } else if (type == complex_to_complex) {
            dftComplexToComplex(inputPtr,
                                twiddlesPtr,
                                outputPtr,
                                inputSize,
                                signalSize,
                                outputSize,
                                parallelize,
                                cpuParallel);
        } else if (type == complex_to_real) {
            dftComplexToReal(inputPtr,
                             twiddlesPtr,
                             outputPtr,
                             inputSize,
                             signalSize,
                             outputSize,
                             parallelize,
                             cpuParallel);
        }
    }
};

void RDFT::createPrimitive() {
    RDFTKey key{};
    key.isInverse = inverse;

    auto buildExecutor = [&](const RDFTKey& key) -> std::shared_ptr<RDFTExecutor> {
        std::shared_ptr<RDFTExecutor> executor;
        NodeDesc* primDesc = getSelectedPrimitiveDescriptor();
#if defined(OPENVINO_ARCH_X86_64)
        if (mayiuse(cpu::x64::avx2)) {
            executor = std::make_shared<RDFTJitExecutor>(key.isInverse, primDesc);
            return executor;
        }
#endif
        executor = std::make_shared<RDFTRefExecutor>(key.isInverse);
        primDesc->setImplementationType(ref_any);
        return executor;
    };

    auto cache = context->getParamsCache();
    auto result = cache->getOrCreate(key, buildExecutor);
    executor = result.first;

    Node::createPrimitive();
}

std::shared_ptr<RDFTExecutor> RDFTExecutor::build(bool inverse, NodeDesc* primDesc) {
    std::shared_ptr<RDFTExecutor> executor;
#if defined(OPENVINO_ARCH_X86_64)
    using namespace dnnl::impl;
    using namespace dnnl::impl::cpu::x64;
    if (mayiuse(cpu::x64::avx2)) {
        executor = std::make_shared<RDFTJitExecutor>(inverse, primDesc);
        return executor;
    }
#endif
    executor = std::make_shared<RDFTRefExecutor>(inverse);
    primDesc->setImplementationType(ref_any);
    return executor;
}

}  // namespace ov::intel_cpu::node

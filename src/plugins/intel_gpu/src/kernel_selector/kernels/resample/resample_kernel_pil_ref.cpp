// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "resample_kernel_pil_ref.h"
#include "kernel_selector_utils.h"

namespace kernel_selector {

enum AxisIndex {
    eVertical,
    eHorizontal
};

namespace {

Tensor::DataChannelName Convert(InterpolateAxis axis) {
    switch (axis) {
    case InterpolateAxis::BATCH:
        return Tensor::DataChannelName::BATCH;
    case InterpolateAxis::FEATURE:
        return Tensor::DataChannelName::FEATURE;
    case InterpolateAxis::W:
        return Tensor::DataChannelName::W;
    case InterpolateAxis::Z:
        return Tensor::DataChannelName::Z;
    case InterpolateAxis::Y:
        return Tensor::DataChannelName::Y;
    case InterpolateAxis::X:
        return Tensor::DataChannelName::X;
    default:
        throw std::invalid_argument("InterpolateAxis is out of range.");
    }
}

int ConvertToNCHW(InterpolateAxis axis) {
    switch (axis) {
    case InterpolateAxis::BATCH:
        return 0;
    case InterpolateAxis::FEATURE:
        return 1;
    case InterpolateAxis::Y:
        return 2;
    case InterpolateAxis::X:
        return 3;
    default:
        throw std::invalid_argument("InterpolateAxis is out of NCHW range.");
    }
}

Tensor::Dim ExtractDim(const DataTensor& tensor, InterpolateAxis axis) {
    return DataTensor::Extract(tensor.GetLayout(), Convert(axis), tensor.GetDims());
}

size_t getInputHorizontalSize(const resample_params& params, bool with_pad = false) {
    auto inputHorizontalSize = ExtractDim(params.inputs[0], params.axes[eHorizontal]).v;
    if (with_pad) {
        inputHorizontalSize += params.pads_begin[ConvertToNCHW(params.axes[eHorizontal])];
        inputHorizontalSize += params.pads_end[ConvertToNCHW(params.axes[eHorizontal])];
    }
    return inputHorizontalSize;
}

size_t getInputVerticalSize(const resample_params& params, bool with_pad = false) {
    auto inputVerticalSize = ExtractDim(params.inputs[0], params.axes[eVertical]).v;
    if (with_pad) {
        inputVerticalSize += params.pads_begin[ConvertToNCHW(params.axes[eVertical])];
        inputVerticalSize += params.pads_end[ConvertToNCHW(params.axes[eVertical])];
    }
    return inputVerticalSize;
}

size_t getOutputHorizontalSize(const resample_params& params) {
    return ExtractDim(params.outputs[0], params.axes[eHorizontal]).v;
}

size_t getOutputVerticalSize(const resample_params& params) {
    return ExtractDim(params.outputs[0], params.axes[eVertical]).v;
}

bool IsIdentityResample(const resample_params& params) {
    return getInputHorizontalSize(params, true) == getOutputHorizontalSize(params) &&
           getInputVerticalSize(params, true) == getOutputVerticalSize(params);
}

bool NeedHorizontalPass(const resample_params& params) {
    // Force a horizontal pass for identity resample (both axes unchanged) to avoid zero kernels.
    return IsIdentityResample(params) ||
           getInputHorizontalSize(params, true) != getOutputHorizontalSize(params);
}

bool NeedVerticalPass(const resample_params& params) {
    return getInputVerticalSize(params, true) != getOutputVerticalSize(params);
}

std::size_t GetKernelsNum(const resample_params& params) {
    auto horizontal_kernels_num = NeedHorizontalPass(params) ? 2 : 0;
    auto vertical_kernels_num = NeedVerticalPass(params) ? 2 : 0;
    return horizontal_kernels_num + vertical_kernels_num;
}

// Pillow's filter support (1 for bilinear, 2 for bicubic) widened by the downscale factor (filter_scale >= 1), so a
// downscale is antialiased like Pillow's precompute_coeffs() and ov::reference::interpolate_pil, for both filters.
float GetFilterSupport(const resample_params& params, float filter_scale) {
    const float filter_support = params.resampleType == ResampleType::BILINEAR_PILLOW ? 1.F : 2.F;
    return filter_support * filter_scale;
}

std::size_t GetFirstRow(const resample_params& params) {
    float scale = static_cast<float>(getInputVerticalSize(params, true)) / static_cast<float>(getOutputVerticalSize(params));
    float filter_scale = std::max(1.F, scale);
    float support = GetFilterSupport(params, filter_scale);
    float center = 0.5F * scale;
    auto xmin = std::max(0, static_cast<int>(center - support + 0.5F));
    return xmin;
}

std::size_t GetLastRow(const resample_params& params) {
    auto inputVerticalSize = getInputVerticalSize(params, true);
    auto outputVerticalSize = getOutputVerticalSize(params);
    float scale = static_cast<float>(inputVerticalSize) / static_cast<float>(outputVerticalSize);
    float filter_scale = std::max(1.F, scale);
    float support = GetFilterSupport(params, filter_scale);
    float center = (outputVerticalSize - 0.5F) * scale;
    auto xmax = std::min(inputVerticalSize, static_cast<std::size_t>(center + support + 0.5F));
    return xmax;
}

DataTensor GetIntermediateBufferSize(const resample_params& params) {
    const auto& output = params.outputs[0];
    auto layout = output.GetLayout();
    auto ybox_first = GetFirstRow(params);
    auto ybox_last = GetLastRow(params);
    std::vector<size_t> dims = output.LogicalDims();
    auto channelIndex = DataTensor::Channelndex(layout, Convert(params.axes[eVertical]));
    OPENVINO_ASSERT(channelIndex >= 0, "Invalid layout channel index");

    dims[channelIndex] = ybox_last - ybox_first;
    DataTensor result{dims, params.inputs[0].GetDType(), layout};
    return result;
}

// The coefficient kernels compute one output column/row per work-item and return early for ids >= OUT_DIM_SIZE, so
// the GWS is rounded up to a multiple of the LWS. Without the rounding, an output size above maxWorkGroupSize that is
// not a multiple of it (e.g. 3392 with maxWorkGroupSize 1024) gives a GWS that is not divisible by the LWS, the kernel
// is rejected by CheckDispatchData and the node has no implementation.
ResampleKernelBase::DispatchData GetCoefficientsDispatchData(size_t outputSize, size_t maxWorkGroupSize) {
    ResampleKernelBase::DispatchData dispatchData;
    const size_t lws = std::max<size_t>(1, std::min(outputSize, maxWorkGroupSize));
    dispatchData.gws = {RoundUp(outputSize, lws), 1, 1};
    dispatchData.lws = {lws, 1, 1};
    return dispatchData;
}

} // anonymous namespace

ParamsKey ResampleKernelPilRef::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::UINT8);
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableDifferentTypes();
    k.EnableAllInputLayout();
    k.EnableAllOutputLayout();
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableResampleType(ResampleType::BILINEAR_PILLOW);
    k.EnableResampleType(ResampleType::BICUBIC_PILLOW);
    return k;
}

inline ResampleKernelPilRef::KernelId& operator++(ResampleKernelPilRef::KernelId &id) {
  using IntType = typename std::underlying_type<ResampleKernelPilRef::KernelId>::type;
  id = static_cast<ResampleKernelPilRef::KernelId>((static_cast<IntType>(id) + 1));
  return id;
}

ResampleKernelBase::DispatchData ResampleKernelPilRef::SetDefaultForKernel(KernelId id, const resample_params& arg) {
    ResampleKernelBase::DispatchData dispatchData;
    switch (id) {
    case ResampleKernelPilRef::eCalcHorizontalCoefficients: {
        return GetCoefficientsDispatchData(getOutputHorizontalSize(arg), arg.engineInfo.maxWorkGroupSize);
    }
    case ResampleKernelPilRef::eResampleHorizontal: {
        const auto& output = NeedVerticalPass(arg) ? GetIntermediateBufferSize(arg) : arg.outputs[0];
        auto in_layout = arg.inputs[0].GetLayout();
        auto out_layout = arg.outputs[0].GetLayout();
        std::vector<std::vector<Tensor::DataChannelName>> dims_by_gws = {{ Tensor::DataChannelName::X },
            { Tensor::DataChannelName::Y },
            { Tensor::DataChannelName::FEATURE, Tensor::DataChannelName::BATCH }};
        dispatchData.gws = { output.X().v, output.Y().v, output.Feature().v * output.Batch().v };
        dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, arg.engineInfo, in_layout, out_layout, dims_by_gws);
        return dispatchData;
    }
    case ResampleKernelPilRef::eCalcVerticalCoefficients: {
        return GetCoefficientsDispatchData(getOutputVerticalSize(arg), arg.engineInfo.maxWorkGroupSize);
    }
    case ResampleKernelPilRef::eResampleVertical: {
        const auto& output = arg.outputs[0];
        auto in_layout = arg.inputs[0].GetLayout();
        auto out_layout = arg.outputs[0].GetLayout();
        std::vector<std::vector<Tensor::DataChannelName>> dims_by_gws = {{ Tensor::DataChannelName::X },
            { Tensor::DataChannelName::Y },
            { Tensor::DataChannelName::FEATURE, Tensor::DataChannelName::BATCH }};
        dispatchData.gws = { output.X().v, output.Y().v, output.Feature().v * output.Batch().v };
        dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, arg.engineInfo, in_layout, out_layout, dims_by_gws);
        return dispatchData;
    }
    default:
        throw std::invalid_argument("Kernel index is out of range. Kernel index for resample_pillow should be in range 0..3.");
    }
    return dispatchData;
}

static void SetKernelArguments(const resample_params& params, ResampleKernelPilRef::KernelId kernelId,
                               cldnn::arguments_desc& arguments,
                               std::vector<InternalBuffer>& internalBuffers, const uint32_t fusedCount) {
    /* maximum number of coeffs */
    switch (kernelId) {
    case ResampleKernelPilRef::eCalcHorizontalCoefficients: {
        auto inputHorizontalSizeWithPadding = getInputHorizontalSize(params, true);
        auto outputHorizontalSize = getOutputHorizontalSize(params);
        float scale = static_cast<float>(inputHorizontalSizeWithPadding) / outputHorizontalSize;
        float filter_scale = std::max(1.F, scale);
        float support = GetFilterSupport(params, filter_scale);
        int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;

        arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0}); // coefficients
        internalBuffers.push_back(outputHorizontalSize * ksize * sizeof(float));
        arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1}); // bounds
        internalBuffers.push_back(outputHorizontalSize * 2 * sizeof(int));
        break;
    }
    case ResampleKernelPilRef::eResampleHorizontal: {
        arguments.push_back({ArgumentDescriptor::Types::INPUT, 0});           // input image
        arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0}); // coefficients
        arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1}); // bounds
        if (NeedVerticalPass(params)) {
            arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 2}); // output
            auto intermediateBufferTensor = GetIntermediateBufferSize(params);
            internalBuffers.push_back(intermediateBufferTensor.PhysicalSize() *
                BytesPerElement(intermediateBufferTensor.GetDType()));
        } else {
            arguments.push_back({ArgumentDescriptor::Types::OUTPUT, 0}); // output
            for (uint32_t i = 0; i < fusedCount; i++) {
                arguments.push_back({ArgumentDescriptor::Types::INPUT_OF_FUSED_PRIMITIVE, i});
            }
        }
        break;
    }
    case ResampleKernelPilRef::eCalcVerticalCoefficients: {
        auto inputVerticalSizeWithPadding = getInputVerticalSize(params, true);
        auto outputVerticalSize = getOutputVerticalSize(params);
        float scale = static_cast<float>(inputVerticalSizeWithPadding) / outputVerticalSize;
        float filter_scale = std::max(1.F, scale);
        float support = GetFilterSupport(params, filter_scale);
        int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;

        internalBuffers.push_back(outputVerticalSize * ksize * sizeof(float)); // coefficients
        internalBuffers.push_back(outputVerticalSize * 2 * sizeof(int));       // bounds
        if (NeedHorizontalPass(params)) {
            arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 3}); // coefficients
            arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 4}); // bounds
        } else {
            arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0}); // coefficients
            arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1}); // bounds
        }
        break;
    }
    case ResampleKernelPilRef::eResampleVertical: {
        if (NeedHorizontalPass(params)) {
            arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 2}); // input image
            arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 3}); // coefficients
            arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 4}); // bounds
            arguments.push_back({ArgumentDescriptor::Types::OUTPUT, 0}); // output
        } else {
            arguments.push_back({ArgumentDescriptor::Types::INPUT, 0});           // input image
            arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0}); // coefficients
            arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1}); // bounds
            arguments.push_back({ArgumentDescriptor::Types::OUTPUT, 0});          // output
        }

        for (uint32_t i = 0; i < fusedCount; i++) {
            arguments.push_back({ArgumentDescriptor::Types::INPUT_OF_FUSED_PRIMITIVE, i});
        }

        break;
    }
    default:
        throw std::invalid_argument("Kernel index is out of range. Kernel index for resample_pillow should be in range 0..3.");
    }
}

JitConstants ResampleKernelPilRef::GetJitConstantsForKernel(KernelId id, const resample_params& params) const {
    auto jit_constants = MakeBaseParamsJitConstants(params);
    jit_constants.AddConstants({
        MakeJitConstant("ENABLE_BILINEAR_PILLOW_MODE", params.resampleType == ResampleType::BILINEAR_PILLOW),
        MakeJitConstant("ENABLE_BICUBIC_PILLOW_MODE", params.resampleType == ResampleType::BICUBIC_PILLOW),
        MakeJitConstant("RESAMPLE_PILLOW_STAGE", static_cast<int>(id)),
        MakeJitConstant("STAGE_CALC_HORIZONTAL_COEFFICIENTS", static_cast<int>(eCalcHorizontalCoefficients)),
        MakeJitConstant("STAGE_RESAMPLE_HORIZONTAL", static_cast<int>(eResampleHorizontal)),
        MakeJitConstant("STAGE_CALC_VERTICAL_COEFFICIENTS", static_cast<int>(eCalcVerticalCoefficients)),
        MakeJitConstant("STAGE_RESAMPLE_VERTICAL", static_cast<int>(eResampleVertical)),
    });
    jit_constants.Merge(MakeTypeJitConstants(GetAccumulatorType(params), "ACCUMULATOR"));
    switch (id) {
        case eCalcHorizontalCoefficients: {
            auto inputHorizontalSizeWithPadding = getInputHorizontalSize(params, true);
            auto outputHorizontalSize = getOutputHorizontalSize(params);
            float scale = static_cast<float>(inputHorizontalSizeWithPadding) / outputHorizontalSize;
            float filter_scale = std::max(1.F, scale);
            float support = GetFilterSupport(params, filter_scale);
            int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
            jit_constants.AddConstants({
                MakeJitConstant("IN_DIM_BEGIN", 0.F),
                MakeJitConstant("IN_DIM_END", static_cast<float>(inputHorizontalSizeWithPadding)),
                MakeJitConstant("IN_DIM_SIZE", static_cast<int>(inputHorizontalSizeWithPadding)),
                MakeJitConstant("OUT_DIM_SIZE", static_cast<int>(outputHorizontalSize)),
                MakeJitConstant("SCALE", scale),
                MakeJitConstant("FILTER_SCALE", filter_scale),
                MakeJitConstant("SUPPORT", support),
                MakeJitConstant("KSIZE", ksize),
                MakeJitConstant("CUBE_COEFF", params.cube_coeff),
            });
            break;
        }
        case eResampleHorizontal: {
            auto inputHorizontalSizeWithPadding = getInputHorizontalSize(params, true);
            auto outputHorizontalSize = getOutputHorizontalSize(params);
            float scale = static_cast<float>(inputHorizontalSizeWithPadding) / outputHorizontalSize;
            float filter_scale = std::max(1.F, scale);
            float support = GetFilterSupport(params, filter_scale);
            int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
            auto ybox_first = GetFirstRow(params);
            const bool needVerticalPass = NeedVerticalPass(params);
            jit_constants.AddConstants({MakeJitConstant("INTERMEDIATE_BUF", GetIntermediateBufferSize(params)),
                MakeJitConstant("BEGIN_PADDING_BATCH", params.pads_begin[0]),
                MakeJitConstant("BEGIN_PADDING_FEATURE", params.pads_begin[1]),
                MakeJitConstant("BEGIN_PADDING_Y", params.pads_begin[2]),
                MakeJitConstant("BEGIN_PADDING_X", params.pads_begin[3]),
                MakeJitConstant("BATCH_IS_HORIZONTAL_AXIS", params.axes[eHorizontal] == InterpolateAxis::BATCH),
                MakeJitConstant("FEATURE_IS_HORIZONTAL_AXIS", params.axes[eHorizontal] == InterpolateAxis::FEATURE),
                MakeJitConstant("Y_IS_HORIZONTAL_AXIS", params.axes[eHorizontal] == InterpolateAxis::Y),
                MakeJitConstant("X_IS_HORIZONTAL_AXIS", params.axes[eHorizontal] == InterpolateAxis::X),
                MakeJitConstant("BATCH_HORIZONTAL_OFFSET", params.axes[eHorizontal] == InterpolateAxis::BATCH ? ybox_first : 0),
                MakeJitConstant("FEATURE_HORIZONTAL_OFFSET", params.axes[eHorizontal] == InterpolateAxis::FEATURE ? ybox_first : 0),
                MakeJitConstant("Y_HORIZONTAL_OFFSET", params.axes[eHorizontal] == InterpolateAxis::Y ? ybox_first : 0),
                MakeJitConstant("X_HORIZONTAL_OFFSET", params.axes[eHorizontal] == InterpolateAxis::X ? ybox_first : 0),
                MakeJitConstant("ENABLE_VERTICAL_PASS", needVerticalPass),
                MakeJitConstant("ENABLE_HORIZONTAL_PASS", NeedHorizontalPass(params)),
                MakeJitConstant("KSIZE", ksize),
            });
            if (needVerticalPass) {
                jit_constants.AddConstant(MakeJitConstant("RESAMPLE_HORIZONTAL_OUTPUT_TYPE", "INTERMEDIATE_BUF_TYPE"));
            } else {
                jit_constants.AddConstant(MakeJitConstant("RESAMPLE_HORIZONTAL_OUTPUT_TYPE", "OUTPUT_TYPE"));
            }
            break;
        }
        case eCalcVerticalCoefficients: {
            auto inputVerticalSizeWithPadding = getInputVerticalSize(params, true);
            auto outputVerticalSize = getOutputVerticalSize(params);
            float scale = static_cast<float>(inputVerticalSizeWithPadding) / outputVerticalSize;
            float filter_scale = std::max(1.F, scale);
            float support = GetFilterSupport(params, filter_scale);
            int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
            jit_constants.AddConstants({
                MakeJitConstant("IN_DIM_BEGIN", 0.F),
                MakeJitConstant("IN_DIM_END", static_cast<float>(inputVerticalSizeWithPadding)),
                MakeJitConstant("IN_DIM_SIZE", static_cast<int>(inputVerticalSizeWithPadding)),
                MakeJitConstant("OUT_DIM_SIZE", static_cast<int>(outputVerticalSize)),
                MakeJitConstant("SCALE", scale),
                MakeJitConstant("FILTER_SCALE", filter_scale),
                MakeJitConstant("SUPPORT", support),
                MakeJitConstant("KSIZE", ksize),
                MakeJitConstant("CUBE_COEFF", params.cube_coeff),
            });
            break;
        }
        case eResampleVertical: {
            auto inputVerticalSizeWithPadding = getInputVerticalSize(params, true);
            auto outputVerticalSize = getOutputVerticalSize(params);
            float scale = static_cast<float>(inputVerticalSizeWithPadding) / outputVerticalSize;
            float filter_scale = std::max(1.F, scale);
            float support = GetFilterSupport(params, filter_scale);
            int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
            const bool needHorizontalPass = NeedHorizontalPass(params);
            jit_constants.AddConstants({MakeJitConstant("INTERMEDIATE_BUF", GetIntermediateBufferSize(params)),
                MakeJitConstant("BEGIN_PADDING_BATCH", params.pads_begin[0]),
                MakeJitConstant("BEGIN_PADDING_FEATURE", params.pads_begin[1]),
                MakeJitConstant("BEGIN_PADDING_Y", params.pads_begin[2]),
                MakeJitConstant("BEGIN_PADDING_X", params.pads_begin[3]),
                MakeJitConstant("BATCH_IS_VERTICAL_AXIS", params.axes[eVertical] == InterpolateAxis::BATCH),
                MakeJitConstant("FEATURE_IS_VERTICAL_AXIS", params.axes[eVertical] == InterpolateAxis::FEATURE),
                MakeJitConstant("Y_IS_VERTICAL_AXIS", params.axes[eVertical] == InterpolateAxis::Y),
                MakeJitConstant("X_IS_VERTICAL_AXIS", params.axes[eVertical] == InterpolateAxis::X),
                MakeJitConstant("ENABLE_VERTICAL_PASS", NeedVerticalPass(params)),
                MakeJitConstant("ENABLE_HORIZONTAL_PASS", needHorizontalPass),
                MakeJitConstant("KSIZE", ksize),
            });
            if (needHorizontalPass) {
                jit_constants.AddConstant(MakeJitConstant("RESAMPLE_VERTICAL_INPUT_TYPE", "INTERMEDIATE_BUF_TYPE"));
            } else {
                jit_constants.AddConstant(MakeJitConstant("RESAMPLE_VERTICAL_INPUT_TYPE", "INPUT0_TYPE"));
            }

            break;
        }

        default:
            throw std::invalid_argument("Kernel index is out of range. Kernel index for resample_pillow should be in range 0..3.");
        }

    if (!params.fused_ops.empty()) {
        if ((id == eResampleHorizontal && !NeedVerticalPass(params)) || id == eResampleVertical){
            std::vector<std::string> idx_order;
            if (DataTensor::ChannelsCount(params.outputs[0].GetLayout()) == 4) {
                idx_order = {"b", "f", "y", "x"};
            } else if (DataTensor::ChannelsCount(params.outputs[0].GetLayout()) == 5) {
                idx_order = {"b", "f", "z", "y", "x"};
            } else if (DataTensor::ChannelsCount(params.outputs[0].GetLayout()) == 6) {
                idx_order = {"b", "f", "w", "z", "y", "x"};
            }
            FusedOpsConfiguration conf = {"", idx_order, "resample_result", params.inputs[0].GetDType(), 1};
            jit_constants.Merge(MakeFusedOpsJitConstants(params, {conf}));
        }
    }

    return jit_constants;
}

KernelsData ResampleKernelPilRef::GetKernelsData(const Params &params) const {
    const resample_params& resample_parameters = static_cast<const resample_params&>(params);
    KernelData kd = KernelData::Default<resample_params>(params, GetKernelsNum(resample_parameters));
    kd.internalBufferDataType = resample_parameters.inputs[0].GetDType();
    int i = 0;
    for (ResampleKernelPilRef::KernelId id = eCalcHorizontalCoefficients; id < eEnd; ++id) {
        if (!NeedHorizontalPass(resample_parameters) &&
            (id == eCalcHorizontalCoefficients || id == eResampleHorizontal)) {
            continue;
        }
        if (!NeedVerticalPass(resample_parameters) &&
            (id == eCalcVerticalCoefficients || id == eResampleVertical)) {
            continue;
        }
        auto& kernel = kd.kernels[i++];
        const auto entryPoint = GetEntryPoint(kernelName, resample_parameters.layerID, params, i);
        auto jitConstants = GetJitConstantsForKernel(id, resample_parameters);
        const auto jit = CreateJit(kernelName, jitConstants, entryPoint);
        const auto dispatchData = SetDefaultForKernel(id, resample_parameters);
        FillCLKernelData(kernel,
                         dispatchData,
                         params.engineInfo,
                         kernelName,
                         jit,
                         entryPoint,
                         "",
                         false,
                         false,
                         0,
                         0,
                         0);

        const auto fusedCount = GetFusedPrimitiveInputsCount(params);
        SetKernelArguments(resample_parameters, id, kernel.params.arguments, kd.internalBuffers, fusedCount);
    }
    return {kd};
}

} // namespace kernel_selector

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "convolution_kernel_bfyx_os_iyx_osv32.h"
#include <vector>
#include <utility>
#include <algorithm>

namespace kernel_selector {

// Without XMX this kernel runs instead of oneDNN. A half accumulator loses accuracy over the IFM * filter reduction
// (stable-diffusion-v1-5 FP16 on MTL: similarity 0.933 vs 0.998 on CPU), so accumulate in float there.
// The float accumulator costs registers and time, so it is limited to the reductions where it was measured to matter:
// very short reductions (e.g. the 4-channel input convolution) gain nothing, and the long ones gave little accuracy
// per unit of time (SD1.5 UNet: reductions below 3000 taps recover most of the accuracy for +4.5% time, all of
// them for +19%).
static constexpr size_t fp32_acc_min_reduction = 100;
static constexpr size_t fp32_acc_max_reduction = 3000;

static bool use_fp32_accumulation(const convolution_params& cp) {
    if (cp.engineInfo.supports_immad) {
        return false;
    }
    const size_t reduction = cp.weights.IFM().v * cp.filterSize.x * cp.filterSize.y;
    return reduction >= fp32_acc_min_reduction && reduction < fp32_acc_max_reduction;
}

static constexpr size_t sub_group_size = 16;

// The kernel only supports F16, so an input read always covers a whole sub-group.
static constexpr size_t read_chunk_size = sub_group_size;

// Limit estimated register use to 75% and reserve the rest for addresses and loop temporaries.
static constexpr size_t registers_count = 128;
static constexpr size_t reg_threshold = registers_count * 3 / 4;

static std::pair<size_t, size_t> get_bfyx_req_input_block_dims(size_t output_block_width,
                                                               size_t output_block_height,
                                                               const uSize& filter_size,
                                                               const uSize& stride,
                                                               const uSize& dilation,
                                                               size_t sg_size,
                                                               size_t read_chunk_size,
                                                               size_t min_read_size) {
    assert(output_block_width > 0 && output_block_height > 0);
    assert(stride.x > 0 && stride.y > 0);
    assert(filter_size.x > 0 && filter_size.y > 0);

    // Number of elements in X dimension needed from input to compute output block without re-reading input.
    size_t input_block_req_width = (output_block_width - 1) * stride.x + (filter_size.x - 1) * dilation.x + 1;
    // Number of elements in Y dimension needed from input to compute output block without re-reading input.
    size_t input_block_req_height = (output_block_height - 1) * stride.y + (filter_size.y - 1) * dilation.y + 1;

    // Required number of elements in X dimension rounded to nearest >= read chunk size.
    size_t input_block_read_width = std::max(RoundUp(input_block_req_width, read_chunk_size), min_read_size);
    // Number of sub-group-sized vectors of unit type needed to store input block.
    size_t input_block_array_size = CeilDiv(input_block_req_height * input_block_read_width, sg_size);

    return std::make_pair(input_block_array_size, input_block_read_width);
}

// Estimate registers used by weights, accumulators, and the input block.
static size_t get_min_register_usage(const convolution_params& cp, size_t block_width, size_t block_height) {
    // Match NUM_CALC_UNIT_SIZE in the OpenCL kernel.
    const size_t units_per_thread = (cp.weights.OFM().v > sub_group_size) ? 2 : 1;

    size_t weights_registers = units_per_thread;
    // float accumulators take twice the registers of half ones
    size_t output_registers = block_width * block_height * units_per_thread * (use_fp32_accumulation(cp) ? 2 : 1);
    size_t input_registers = get_bfyx_req_input_block_dims(block_width,
                                                           block_height,
                                                           cp.filterSize,
                                                           cp.stride,
                                                           cp.dilation,
                                                           sub_group_size,
                                                           read_chunk_size,
                                                           sub_group_size).first;

    if (use_fp32_accumulation(cp)) {
        input_registers *= 2;  // the input block is kept as float too
    }

    return weights_registers + output_registers + input_registers;
}

// Shrink only when the 1x1 block fits the register budget.
static bool needs_smaller_block(const convolution_params& cp, size_t block_width, size_t block_height) {
    if (get_min_register_usage(cp, block_width, block_height) < reg_threshold) {
        return false;
    }

    return get_min_register_usage(cp, 1, 1) < reg_threshold;
}

ConvolutionKernel_bfyx_os_iyx_osv32::ConvolutionKernel_bfyx_os_iyx_osv32()
    : ConvolutionKernelBase("convolution_gpu_bfyx_os_iyx_osv32") {
    // Generate the dispatch options to the auto-tuner.
    std::vector<size_t> blockWidthSizes = {1, 2, 4, 5, 6, 8, 10, 12, 14, 16};
    std::vector<size_t> blockHeightSizes = {1, 2, 3, 4, 5};
    std::vector<std::string> executionModes = ConvolutionKernelBase::autoTuneOptions;
    const size_t maxBlockSize = 60;

    for (auto executionMode : executionModes) {
        for (auto blockWidth : blockWidthSizes) {
            for (auto blockHeight : blockHeightSizes) {
                if (blockWidth * blockHeight <= maxBlockSize) {
                    autoTuneOptions.emplace_back(AutoTuneOption{blockWidth, blockHeight, executionMode});
                }
            }
        }
    }
}

ParamsKey ConvolutionKernel_bfyx_os_iyx_osv32::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputWeightsType(WeightsType::F16);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBiasPerFeature();
    k.EnableBiasPerOutput();
    k.EnableNonBiasTerm();
    k.EnableBatching();
    k.EnableDilation();
    k.EnableDynamicShapesSupport();
    return k;
}

DeviceFeaturesKey ConvolutionKernel_bfyx_os_iyx_osv32::get_required_device_features_key(const Params& params) const {
    DeviceFeaturesKey k;
    k.requires_subgroups();
    k.requires_subgroup_shuffle();
    k.requires_reqd_subgroup_size();

    return k;
}

ConvolutionKernel_bfyx_os_iyx_osv32::AutoTuneOption ConvolutionKernel_bfyx_os_iyx_osv32::GetAutoTuneOptions(
    const Params& p,
    int autoTuneIndex) const {

    auto shrink_blocks_to_output_size = [](size_t output_x, size_t output_y, size_t& block_x, size_t& block_y, size_t sub_group_size) {
        // how many elements we will compute in each dimension
        size_t computed_x = Align(output_x, block_x);
        size_t computed_y = Align(output_y, block_y);
        // how many simds we need in each dimension
        size_t simds_x = computed_x / block_x;
        size_t simds_y = computed_y / block_y;
        // how many unused values we have in each dimension
        size_t unused_x = computed_x - output_x;
        size_t unused_y = computed_y - output_y;

        block_x -= unused_x / simds_x;
        block_y -= unused_y / simds_y;

        if (simds_x * simds_y >= sub_group_size) {
            block_x = Align(block_x, 2);
            block_y = Align(block_y, 2);
        }
    };

    const convolution_params& cp = static_cast<const convolution_params&>(p);

    if ((autoTuneIndex >= 0) && (autoTuneIndex < static_cast<int>(autoTuneOptions.size())) &&
        !needs_smaller_block(cp,
                             autoTuneOptions[autoTuneIndex].blockWidth,
                             autoTuneOptions[autoTuneIndex].blockHeight)) {
        return autoTuneOptions[autoTuneIndex];
    }

    AutoTuneOption option = {0, 0, EXE_MODE_DEFAULT};

    if (cp.stride.x == 1 && cp.stride.y == 1) {
        if (cp.filterSize.x == 1 && cp.filterSize.y == 1) {
            option.blockWidth = sub_group_size;
            option.blockHeight = 1;
        // if less than 16 values is required to compute one single row of output
        // then each WI shall compute one single row to maximize reuse within SIMD subgroup (this gives very nice
        // performance results)
        } else if (!p.is_shape_agnostic && cp.outputs[0].X().v + (cp.filterSize.x - 1) * cp.dilation.x < sub_group_size) {
            option.blockWidth = cp.outputs[0].X().v;
            option.blockHeight = 1;
        } else if (cp.filterSize.x < 5 && cp.filterSize.y < 5) {
            option.blockWidth = std::min(static_cast<size_t>(sub_group_size - cp.filterSize.x + 1), static_cast<size_t>(8));
            option.blockHeight = 2;
        } else {
            option.blockWidth = 4;
            option.blockHeight = 3;
        }
    } else if (cp.stride.x == 2 && cp.stride.y == 2) {
        option.blockWidth = 5;
        option.blockHeight = 4;
    } else {
        option.blockWidth = 4;
        option.blockHeight = 3;
    }

    // if this is not 1x1 case then shrink filters, other way we're memory bound and it's best to use 16x1 block sizes
    if (!p.is_shape_agnostic && (cp.filterSize.x != 1 || cp.filterSize.y != 1)) {
        shrink_blocks_to_output_size(cp.outputs[0].X().v, cp.outputs[0].Y().v, option.blockWidth, option.blockHeight, sub_group_size);
    }

    // Shrink to the register budget and prefer wider blocks for contiguous memory access.
    while ((option.blockWidth > 1 || option.blockHeight > 1) &&
           needs_smaller_block(cp, option.blockWidth, option.blockHeight)) {
        if (option.blockHeight >= option.blockWidth) {
            option.blockHeight--;
        } else {
            option.blockWidth--;
        }
    }

    return option;
}

ConvolutionKernelBase::DispatchData ConvolutionKernel_bfyx_os_iyx_osv32::SetDefault(const convolution_params& cp,
                                                                                    int autoTuneIndex) const {
    DispatchData dispatchData = ConvolutionKernelBase::SetDefault(cp);

    const auto of_maps = CeilDiv(cp.outputs[0].Feature().v, 2);
    const size_t of_threads_per_batch = RoundUp(of_maps, sub_group_size);

    auto tuneOptions = GetAutoTuneOptions(cp, autoTuneIndex);
    dispatchData.cldnnStyle.blockWidth = tuneOptions.blockWidth;
    dispatchData.cldnnStyle.blockHeight = tuneOptions.blockHeight;

    auto input_block_dims = get_bfyx_req_input_block_dims(dispatchData.cldnnStyle.blockWidth,
                                                          dispatchData.cldnnStyle.blockHeight,
                                                          cp.filterSize,
                                                          cp.stride,
                                                          cp.dilation,
                                                          sub_group_size,
                                                          read_chunk_size,
                                                          sub_group_size);
    dispatchData.cldnnStyle.inputBlockArraySize = input_block_dims.first;
    dispatchData.cldnnStyle.inputBlockWidth = input_block_dims.second;

    dispatchData.gws[0] = CeilDiv(cp.outputs[0].X().v, dispatchData.cldnnStyle.blockWidth);
    dispatchData.gws[1] = CeilDiv(cp.outputs[0].Y().v, dispatchData.cldnnStyle.blockHeight);
    dispatchData.gws[2] = of_threads_per_batch * cp.outputs[0].Batch().v;

    dispatchData.lws[0] = 1;
    dispatchData.lws[1] = 1;
    dispatchData.lws[2] = sub_group_size;

    return dispatchData;
}

KernelsPriority ConvolutionKernel_bfyx_os_iyx_osv32::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_3;
}

bool ConvolutionKernel_bfyx_os_iyx_osv32::Validate(const Params& p) const {
    if (!ConvolutionKernelBase::Validate(p) || !ConvolutionCheckInput(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (!IsSIMDSizeSupported(p.engineInfo, 16)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    // On Xe2+ the scatter input reads in this kernel can access memory beyond
    // the allocated input buffer for certain dynamic-shape configurations.
    // Pre-Xe2 hardware silently returns zero for OOB reads but Xe2 raises
    // CL_OUT_OF_RESOURCES. Disable for dynamic shapes on Xe2+.
    if (p.is_shape_agnostic) {
        const auto ip_major = static_cast<uint32_t>(p.engineInfo.ip_version >> 16);
        const bool is_xe2_or_later = p.engineInfo.arch >= gpu_arch::xe2 ||
                                     (p.engineInfo.arch == gpu_arch::unknown && ip_major >= 20);
        if (is_xe2_or_later) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }

    // To prevent big sized filter which causes lots of CL build time.
    const size_t acceptable_filter_size = 1024;     // This acceptable size was decided by heuristics
    const auto& params = static_cast<const convolution_params&>(p);
    auto filter_size = params.filterSize.x * params.filterSize.y;
    if (filter_size >= acceptable_filter_size) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    return true;
}

JitConstants ConvolutionKernel_bfyx_os_iyx_osv32::GetJitConstants(const convolution_params& params,
                                                                  const DispatchData& dispatchData) const {
    const auto of_maps = params.outputs[0].Feature().v;
    const size_t of_threads_per_batch = RoundUp(of_maps, sub_group_size);
    size_t leftovers = of_threads_per_batch - of_maps;

    auto jit = Parent::GetJitConstantsWithLoopUnroll(params, dispatchData);

    if (!params.fused_ops.empty()) {
        auto input_dt = GetUnitType(params);
        FusedOpsConfiguration conf_scalar = {"", {"batch_idx", "feature_num", "(or+r)", "(oc+c)"}, "dst", input_dt, 1 };
        jit.Merge(MakeFusedOpsJitConstants(params, {conf_scalar}));
    }

    jit.AddConstant(MakeJitConstant("ACCUMULATE_FP32", use_fp32_accumulation(params) ? 1 : 0));
    jit.AddConstant(MakeJitConstant("OSV_SIZE", 32));
    jit.AddConstant(MakeJitConstant("SUB_GROUP_SIZE", sub_group_size));
    jit.AddConstant(MakeJitConstant("OUTPUT_BLOCK_WIDTH", dispatchData.cldnnStyle.blockWidth));
    jit.AddConstant(MakeJitConstant("OUTPUT_BLOCK_HEIGHT", dispatchData.cldnnStyle.blockHeight));
    jit.AddConstant(MakeJitConstant("IN_BLOCK_ARRAY_SIZE", dispatchData.cldnnStyle.inputBlockArraySize));
    jit.AddConstant(MakeJitConstant("IN_BLOCK_WIDTH", dispatchData.cldnnStyle.inputBlockWidth));

    if (leftovers) {
        jit.AddConstant(MakeJitConstant("LEFTOVERS", leftovers));
    }

    return jit;
}

KernelsData ConvolutionKernel_bfyx_os_iyx_osv32::GetKernelsData(const Params& params) const {
    return GetTunedKernelsDataByIndex(params);
}

KernelsData ConvolutionKernel_bfyx_os_iyx_osv32::GetKernelsDataForAutoTune(const Params& params) const {
    if (!Validate(params)) {
        return {};
    }

    KernelsData res = {};

    for (size_t i = 0; i < autoTuneOptions.size(); i++) {
        KernelsData kd = GetTunedKernelsDataByIndex(params, static_cast<int>(i));
        if (!kd.empty()) {
            res.emplace_back(kd[0]);
        }
    }

    return res;
}

}  // namespace kernel_selector

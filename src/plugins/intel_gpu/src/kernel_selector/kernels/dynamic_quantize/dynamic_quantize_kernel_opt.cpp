// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dynamic_quantize_kernel_opt.h"
#include "kernel_selector_utils.h"
#include <string>


static constexpr size_t simd = 16;

namespace kernel_selector {

enum class DynQuanMode {
    SMALL_GS = 1,
    LARGE_GS = 2,
    PER_TOKEN = 3
};

// Length of the dimension the quantization groups are formed along. Returns 0 when the layout keeps that
// dimension dynamic and it could not be resolved from the consuming fully connected either, in which case
// the group count is unknown and this kernel is not applicable.
static size_t get_input_f_size(const dynamic_quantize_params& params) {
    size_t input_f = params.inputs[0].Feature().v;
    // 3D input
    if (params.outputs[0].GetLayout() == DataLayout::bfyx) {
        input_f = params.inputs[0].Y().v * params.inputs[0].X().v;
    }

    // In Some model, input_f could be dynamic in input0. It refers to IFM value of weight.
    if (params.inputs[0].is_dynamic() && input_f == 0) {
        return params.fc_ifm_size;
    }

    return input_f;
}

static std::pair<size_t, size_t> get_input_bf_size(const dynamic_quantize_params& params) {
    size_t input_batch = params.inputs[0].Batch().v;
    // 3D input
    if (params.outputs[0].GetLayout() == DataLayout::bfyx) {
        input_batch = params.inputs[0].Batch().v * params.inputs[0].Feature().v;
    }

    // Validate() rejects this kernel when the size cannot be resolved, so it is known to be set here
    const auto input_f = get_input_f_size(params);
    OPENVINO_ASSERT(input_f != 0, "[GPU] Invalid fc_ifm_size value");

    return {input_batch, input_f};
}

static DynQuanMode get_dynamic_quantize_mode(const dynamic_quantize_params& params) {
    auto gs = params.group_sizes.back();
    if (gs == std::numeric_limits<uint64_t>::max()) {
        return DynQuanMode::PER_TOKEN;
    }
    if (gs > simd * 2) {
        return DynQuanMode::LARGE_GS;
    }
    return DynQuanMode::SMALL_GS;
}

static size_t get_match_vector_size(const dynamic_quantize_params& params) {
    auto block_sizes = { 8, 4, 2 };
    auto bf = get_input_bf_size(params);
    auto f = bf.second;
    auto gs = params.group_sizes.back();
    size_t max_vec_size = (gs != std::numeric_limits<uint64_t>::max()) ? gs / simd : 8;

    for (auto block_size : block_sizes) {
        if (static_cast<size_t>(block_size) <= max_vec_size && (f / simd) % block_size == 0) {
            return block_size;
        }
    }

    return 1;
}

static size_t get_large_gs_block_num(size_t total_block_num, size_t blocks_per_group) {
    if (blocks_per_group > 1) {
        return (total_block_num > 32) ? 32 : total_block_num;
    }
    if (total_block_num <= 16) {
        return total_block_num;
    }
    if (total_block_num % 16 == 0) {
        return 16;
    }
    if (total_block_num % 8 == 0) {
        return 8;
    }
    return 4;
}

static bool has_inner_padding_or_unaligned_offset(const DataTensor& tensor, DataLayout layout) {
    if (tensor.GetFirstElementOffset() != 0 || tensor.GetViewOffset() != 0) {
        return true;
    }
    if (layout == DataLayout::bf) {
        const auto& f = tensor.Feature();
        return f.pad.is_dynamic || f.pad.before != 0 || f.pad.after != 0;
    }
    if (layout == DataLayout::bfyx) {
        const auto& x = tensor.X();
        const auto& y = tensor.Y();
        return x.pad.is_dynamic || x.pad.before != 0 || x.pad.after != 0 ||
               y.pad.is_dynamic || y.pad.before != 0 || y.pad.after != 0;
    }
    return true;
}

ParamsKey DynamicQuantizeKernelOpt::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::UINT8);
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableOutputDataType(Datatype::F4E2M1);
    k.EnableOutputDataType(Datatype::F8E4M3);
    k.EnableOutputDataType(Datatype::F8E5M2);
    k.EnableOutputDataType(Datatype::F8E8M0);
    k.EnableDifferentTypes();
    k.EnableInputLayout(DataLayout::bf);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bf);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableDynamicShapesSupport();
    return k;
}

JitConstants DynamicQuantizeKernelOpt::GetJitConstants(const dynamic_quantize_params& params) const {
    JitConstants jit = MakeBaseParamsJitConstants(params);

    auto vec_size = get_match_vector_size(params);
    auto bf_size = get_input_bf_size(params);
    auto total_block_num = bf_size.second / (simd * vec_size);
    auto mode = get_dynamic_quantize_mode(params);

    jit.AddConstant(MakeJitConstant("VEC_SIZE", vec_size));
    jit.AddConstant(MakeJitConstant("SIMD", simd));
    jit.AddConstant(MakeJitConstant("QUANTIZE_GROUP_SIZE", params.group_sizes.back()));
    jit.AddConstant(MakeJitConstant("BLOCKS_PER_GROUP", params.group_sizes.back() / simd / vec_size));
    jit.AddConstant(MakeJitConstant("ASYMMETRIC_QUANTIZATION", params.use_asymmetric_quantization));
    jit.AddConstant(MakeJitConstant("GENERATE_PRECOMPUTED_REDUCTION", params.generate_precomputed_reduction));
    jit.AddConstant(MakeJitConstant("DYNAMIC_QUANTIZAION_IMPL_MODE", static_cast<int>(mode)));
    jit.AddConstant(MakeJitConstant("MODE_SMALL_GS", static_cast<int>(DynQuanMode::SMALL_GS)));
    jit.AddConstant(MakeJitConstant("MODE_LARGE_GS", static_cast<int>(DynQuanMode::LARGE_GS)));
    jit.AddConstant(MakeJitConstant("MODE_PER_TOKEN", static_cast<int>(DynQuanMode::PER_TOKEN)));
    jit.AddConstant(MakeJitConstant("F4E2M1_OUTPUT", params.outputs[0].GetDType() == Datatype::F4E2M1 ? 1 : 0));
    jit.AddConstant(MakeJitConstant("F8E5M2_OUTPUT", params.outputs[0].GetDType() == Datatype::F8E5M2 ? 1 : 0));
    jit.AddConstant(MakeJitConstant("F8E4M3_OUTPUT", params.outputs[0].GetDType() == Datatype::F8E4M3 ? 1 : 0));
    jit.AddConstant(MakeJitConstant("IS_MXFP", params.outputs[1].GetDType() == Datatype::F8E8M0 ? 1 : 0));
    jit.Merge(GetTensorFriendlyWorkGroupsJit(params.outputs[0]));
    jit.AddConstant(MakeJitConstant("TOTAL_BLOCK_NUM", total_block_num));
    const size_t blocks_per_group =
        (mode == DynQuanMode::LARGE_GS) ? (params.group_sizes.back() / (simd * vec_size)) : 1;
    size_t block_num = (mode == DynQuanMode::LARGE_GS)
                           ? get_large_gs_block_num(total_block_num, blocks_per_group)
                           : ((total_block_num > 16) ? 16 : total_block_num);
    jit.AddConstant(MakeJitConstant("BLOCK_NUM", block_num));

    const bool is_f8_f4 = cldnn::one_of(params.outputs[0].GetDType(),
                                        {Datatype::F4E2M1, Datatype::F8E4M3, Datatype::F8E5M2, Datatype::F8E8M0});
    const bool is_in_16bit = cldnn::one_of(params.inputs[0].GetDType(), {Datatype::F16, Datatype::BF16});
    const bool is_out_8bit_int = cldnn::one_of(params.outputs[0].GetDType(), {Datatype::INT8, Datatype::UINT8});
    const bool valid_x_stride = (mode == DynQuanMode::PER_TOKEN) ||
                                (params.outputs[0].GetLayout() == DataLayout::bf) ||
                                (!params.inputs[0].X().is_dynamic && params.inputs[0].X().v <= 1 &&
                                 !params.outputs[0].X().is_dynamic && params.outputs[0].X().v <= 1);
    const bool can_use_sg_block_io = !is_f8_f4 &&
                                     is_in_16bit &&
                                     is_out_8bit_int &&
                                     (vec_size == 2 || vec_size == 4 || vec_size == 8) &&
                                     params.inputs[0].SimpleLayout() &&
                                     params.outputs[0].SimpleLayout() &&
                                     !has_inner_padding_or_unaligned_offset(params.inputs[0], params.inputs[0].GetLayout()) &&
                                     !has_inner_padding_or_unaligned_offset(params.outputs[0], params.outputs[0].GetLayout()) &&
                                     valid_x_stride &&
                                     ((total_block_num * simd * vec_size) % 16 == 0);
    jit.AddConstant(MakeJitConstant("CAN_USE_SG_BLOCK_IO", can_use_sg_block_io ? 1 : 0));

    auto has_no_padding_or_offset = [](const DataTensor& tensor) {
        if (!tensor.SimpleLayout() || tensor.GetFirstElementOffset() != 0 || tensor.GetViewOffset() != 0) {
            return false;
        }
        for (const auto& dim : tensor.GetDims()) {
            if (dim.pad.is_dynamic || dim.pad.before != 0 || dim.pad.after != 0) {
                return false;
            }
        }
        return true;
    };
    const bool can_use_flat_offset = can_use_sg_block_io &&
                                     (params.outputs.size() >= 2) &&
                                     (bf_size.second == total_block_num * simd * vec_size) &&
                                     (mode != DynQuanMode::LARGE_GS || (blocks_per_group > 0 && (total_block_num % blocks_per_group) == 0)) &&
                                     has_no_padding_or_offset(params.inputs[0]) &&
                                     std::all_of(params.outputs.begin(), params.outputs.end(), has_no_padding_or_offset);
    jit.AddConstant(MakeJitConstant("CAN_USE_FLAT_OFFSET", can_use_flat_offset ? 1 : 0));

    if (mode == DynQuanMode::PER_TOKEN)  {
        size_t aligned_block_num = (total_block_num > 16) ? Align(total_block_num, 16) : total_block_num;
        jit.AddConstant(MakeJitConstant("ALIGNED_BLOCK_NUM", aligned_block_num));
    }

    return jit;
}

CommonDispatchData DynamicQuantizeKernelOpt::SetDefault(const dynamic_quantize_params& params) const {
    CommonDispatchData dispatchData;
    auto mode = get_dynamic_quantize_mode(params);

    if (mode == DynQuanMode::SMALL_GS) {
        auto bf_size = get_input_bf_size(params);
        dispatchData.gws = {bf_size.first, bf_size.second / params.group_sizes.back(), 1};
        dispatchData.lws = {1, 1, 1};
    } else if (mode == DynQuanMode::LARGE_GS) {
        auto vec_size = get_match_vector_size(params);
        auto bf_size = get_input_bf_size(params);
        const size_t total_block_num = bf_size.second / (simd * vec_size);
        const size_t blocks_per_group = params.group_sizes.back() / (simd * vec_size);
        size_t batch = bf_size.first;
        size_t block_num = get_large_gs_block_num(total_block_num, blocks_per_group);
        // When blocks_per_group == 1, each subgroup quantizes a full group without SLM
        // synchronization, so one WG of block_num subgroups loops across all groups of a row.
        // For blocks_per_group > 1, pad up to a multiple of block_num so GWS stays divisible by LWS.
        size_t dispatch_block_num = (blocks_per_group == 1) ? block_num : Align(total_block_num, block_num);

        dispatchData.gws = {simd, dispatch_block_num, batch};
        dispatchData.lws = {simd, block_num, 1};
    } else if (mode == DynQuanMode::PER_TOKEN) {
        auto vec_size = get_match_vector_size(params);
        auto bf_size = get_input_bf_size(params);
        size_t total_block_num = bf_size.second / (simd * vec_size);
        size_t batch = bf_size.first;
        size_t block_num = (total_block_num > 16) ? 16 : total_block_num;

        dispatchData.gws = {simd, block_num, batch};
        dispatchData.lws = {simd, block_num, 1};
    } else {
        OPENVINO_ASSERT(false);
    }

    return dispatchData;
}

void DynamicQuantizeKernelOpt::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [this](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const dynamic_quantize_params&>(params);
        auto dispatchData = SetDefault(prim_params);
        OPENVINO_ASSERT(kd.kernels.size() == 1, "[GPU] Invalid kernels size for update dispatch data func");
        kd.kernels[0].params.workGroups.global = dispatchData.gws;
        kd.kernels[0].params.workGroups.local = dispatchData.lws;
        kd.kernels[0].skip_execution = false;

        GPU_DEBUG_TRACE_DETAIL << "Update Dispatch data DynamicQuantizeKernelOpt gws : " << dispatchData.gws[0] << ", "
                << dispatchData.gws[1] << ", " << dispatchData.gws[2] << std::endl;
    };
}

KernelsData DynamicQuantizeKernelOpt::GetKernelsData(const Params& params) const {
    assert(params.GetType() == KernelType::DYNAMIC_QUANTIZE);

    if (!Validate(params)) {
        return {};
    }

    const dynamic_quantize_params& prim_params = static_cast<const dynamic_quantize_params&>(params);
    auto dispatchData = SetDefault(prim_params);

    KernelData kd = KernelData::Default<dynamic_quantize_params>(params);

    auto cldnn_jit = GetJitConstants(prim_params);
    auto entry_point = GetEntryPoint(kernelName, prim_params.layerID, params);
    auto jit = CreateJit(kernelName, cldnn_jit, entry_point);

    GetUpdateDispatchDataFunc(kd);

    auto& kernel = kd.kernels[0];
    FillCLKernelData(kernel,
                     dispatchData,
                     params.engineInfo,
                     kernelName,
                     jit,
                     entry_point,
                     EXE_MODE_DEFAULT,
                     false,
                     false,
                     1,
                     GetFusedPrimitiveInputsCount(params),
                     static_cast<int>(prim_params.outputs.size()),
                     prim_params.is_shape_agnostic);

    return {kd};
}

KernelsPriority DynamicQuantizeKernelOpt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_2;
}

bool DynamicQuantizeKernelOpt::Validate(const Params& params) const {
    if (!KernelBaseOpenCL::Validate(params)) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    const auto& dq_params = static_cast<const dynamic_quantize_params&>(params);

    // The group count is baked into the kernel at compile time, so it cannot be built without knowing
    // the length of the dimension the groups are formed along
    if (get_input_f_size(dq_params) == 0) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    if (get_dynamic_quantize_mode(dq_params) == DynQuanMode::PER_TOKEN && dq_params.generate_precomputed_reduction) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    if (dq_params.generate_precomputed_reduction && cldnn::one_of(dq_params.outputs[0].GetDType(), {Datatype::F4E2M1, Datatype::F8E4M3, Datatype::F8E5M2})) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    auto bf = get_input_bf_size(dq_params);
    if (((bf.second) % (simd * 2)) != 0) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    // For MODE_LARGE_GS, ensure the quantization group fits within a single work_group
    // There is no cross work_group synchronization.
    if (get_dynamic_quantize_mode(dq_params) == DynQuanMode::LARGE_GS) {
        auto vec_size = get_match_vector_size(dq_params);
        size_t block_size = simd * vec_size;
        size_t blocks_per_group = dq_params.group_sizes.back() / block_size;

        // BLOCK_NUM is limited to 32 in GetJitConstants, so we can only handle
        // quantization groups that require <= 32 blocks
        if (blocks_per_group > 32) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
    }

    if (dq_params.inputs[0].GetPaddedVal() != 0 || dq_params.outputs[0].GetPaddedVal() != 0) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    if (dq_params.append_axis != -1) {
        DO_NOT_USE_THIS_KERNEL(params.layerID);
    }

    for (size_t i = 0; i < dq_params.group_sizes.size() - 1; i++) {
        if (dq_params.group_sizes[i] != 1) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
    }

    // Allow only default scales order
    const auto& scales_output_order = dq_params.scales_output_order;
    if (!scales_output_order.empty()) {
        for (size_t i = 0; i < scales_output_order.size(); i++) {
            if (scales_output_order[i] != i) {
                DO_NOT_USE_THIS_KERNEL(params.layerID);
            }
        }
    }

    if (dq_params.use_asymmetric_quantization) {
        if (dq_params.combine_scales_and_zp) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
        if (dq_params.outputs[0].GetDType() != Datatype::UINT8) {
            DO_NOT_USE_THIS_KERNEL(params.layerID);
        }
    }

    return true;
}


}  // namespace kernel_selector


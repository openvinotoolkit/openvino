// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "swiglu_kernel_opt.h"
#include "kernel_selector_utils.h"
#include <algorithm>
#include <string>

namespace kernel_selector {
size_t SwiGLUKernelOpt::GetVecSize(const swiglu_params& params) {
    const size_t in_bytes = BytesPerElement(params.inputs[0].GetDType());
    const size_t out_bytes = BytesPerElement(params.outputs[0].GetDType());
    const size_t max_bytes = std::max(in_bytes, out_bytes);
    if (params.glu_stride == 2) {
        // Interleaved [gate, up] loads 2 * vec_size elements per lane; cap at 16B/lane (vload8 half / vload4 float)
        // so Xe2 LSC issues a single coalesced 128-bit load instead of strided gather messages.
        return (max_bytes <= 2) ? 4 : 2;
    }
    return (max_bytes <= 2) ? 8 : 4;
}

CommonDispatchData SwiGLUKernelOpt::SetDefault(const swiglu_params& params) const {
    CommonDispatchData dispatchData;
    const size_t vec_size = GetVecSize(params);
    const size_t total_elems = params.outputs[0].LogicalSize();
    const size_t num_vecs = std::max<size_t>(1, CeilDiv(total_elems, vec_size));
    const size_t sg_size = (params.engineInfo.arch >= gpu_arch::xe2) ? 32 : 16;
    const size_t max_wgs = std::max<size_t>(1, params.engineInfo.maxWorkGroupSize);
    const size_t max_lws = std::min<size_t>(256, (max_wgs >= sg_size) ? (max_wgs / sg_size) * sg_size : max_wgs);

    size_t lws0 = max_lws;
    if (!(params.is_shape_agnostic && total_elems == 0) && num_vecs < max_lws) {
        const size_t aligned = (max_wgs >= sg_size) ? Align(num_vecs, sg_size) : num_vecs;
        lws0 = std::min<size_t>(std::max<size_t>(1, aligned), max_lws);
    }

    dispatchData.lws = {lws0, 1, 1};
    dispatchData.gws = {Align(num_vecs, lws0), 1, 1};
    return dispatchData;
}

JitConstants SwiGLUKernelOpt::GetJitConstants(const swiglu_params& params, const CommonDispatchData& dispatchData) const {
    JitConstants jit = SwiGLUKernelBase::GetJitConstants(params, dispatchData);
    jit.AddConstant(MakeJitConstant("SWIGLU_VEC_SIZE", GetVecSize(params)));
    const auto in_dt = params.inputs[0].GetDType();
    const auto out_dt = params.outputs[0].GetDType();
    const bool fast_fp_vec = (in_dt == Datatype::F16 || in_dt == Datatype::F32) &&
                             (out_dt == Datatype::F16 || out_dt == Datatype::F32);
    jit.AddConstant(MakeJitConstant("SWIGLU_FAST_FP_VEC", fast_fp_vec ? 1 : 0));
    return jit;
}

ParamsKey SwiGLUKernelOpt::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableInputLayout(DataLayout::bfzyx);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfzyx);
    k.EnableBatching();
    k.EnableDifferentTypes();
    k.EnableDynamicShapesSupport();
    return k;
}

KernelsPriority SwiGLUKernelOpt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_1;
}
}  // namespace kernel_selector

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "swiglu_kernel_ref.h"

#include <string>
#include <vector>

#include "kernel_selector_utils.h"

namespace kernel_selector {
ParamsKey SwiGLUKernelRef::GetSupportedKey() const {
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
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableDifferentTypes();
    k.EnableDynamicShapesSupport();
    return k;
}

KernelsPriority SwiGLUKernelRef::GetKernelsPriority(const Params& /*params*/) const {
    return DONT_USE_IF_HAVE_SOMETHING_ELSE;
}

JitConstants SwiGLUKernelRef::GetJitConstants(const swiglu_params& params,
                                              const CommonDispatchData& dispatchData) const {
    JitConstants jit = SwiGLUKernelBase::GetJitConstants(params, dispatchData);

    if (!params.fused_ops.empty()) {
        std::vector<std::string> idx_order;
        if (params.outputs[0].GetDims().size() == 5) {
            idx_order = {"b", "f", "z", "y", "x"};
        } else {
            idx_order = {"b", "f", "y", "x"};
        }
        FusedOpsConfiguration conf("",
                                   idx_order,
                                   "res",
                                   GetAccumulatorType(params),
                                   1,
                                   LoadType::LT_UNALIGNED,
                                   BoundaryCheck::ENABLED);
        jit.Merge(MakeSwigluFusedOpsJitConstants(params, {conf}));
    }

    return jit;
}
}  // namespace kernel_selector

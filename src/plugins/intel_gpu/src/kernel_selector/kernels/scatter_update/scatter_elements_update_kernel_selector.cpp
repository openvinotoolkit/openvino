// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "scatter_elements_update_kernel_selector.h"

#include "scatter_elements_update_kernel_ref.h"
#include "scatter_elements_update_kernel_row_reduce.h"

namespace kernel_selector {

scatter_elements_update_kernel_selector::scatter_elements_update_kernel_selector() {
    // The row-reduce kernel declines unsupported configurations, so the reference stays the fallback.
    Attach<ScatterElementsUpdateKernelRowReduce>();
    Attach<ScatterElementsUpdateKernelRef>();
}

KernelsData scatter_elements_update_kernel_selector::GetBestKernels(const Params& params) const {
    return GetNaiveBestKernel(params, KernelType::SCATTER_ELEMENTS_UPDATE);
}
}  // namespace kernel_selector

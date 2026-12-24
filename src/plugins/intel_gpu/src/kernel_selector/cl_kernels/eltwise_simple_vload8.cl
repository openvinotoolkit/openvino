// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

KERNEL(eltwise_gpu_vload8)(
    OPTIONAL_SHAPE_INFO_ARG
    INPUTS_DECLS
    __global OUTPUT_TYPE* output
#if HAS_FUSED_OPS_DECLS
    , FUSED_OPS_DECLS
#endif
#if IS_DYNAMIC_CROP
    , int runtime_offset
#endif
)
{
    const size_t global_id = get_global_id(0);

    VLOAD_DECLS

    MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, 8) res;

    DO_ELTWISE

    FUSED_OPS_SECTION

    VSTORE_DECL

}

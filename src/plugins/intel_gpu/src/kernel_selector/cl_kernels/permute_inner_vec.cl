// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

// Permute that keeps X innermost: copies VEC_SIZE consecutive X elements per work item.
// gws = (X / VEC_SIZE, Y * Z * W, F * B)
KERNEL(permute_inner_vec)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output)
{
    const uint x = (uint)get_global_id(0) * VEC_SIZE;
    const uint gid_1 = (uint)get_global_id(1);
#if INPUT0_DIMS == 4
    const uint y = gid_1;
#elif INPUT0_DIMS == 5
    const uint y = gid_1 % INPUT0_SIZE_Y;
    const uint z = gid_1 / INPUT0_SIZE_Y;
#elif INPUT0_DIMS == 6
    const uint y = gid_1 % INPUT0_SIZE_Y;
    const uint z = gid_1 / INPUT0_SIZE_Y % INPUT0_SIZE_Z;
    const uint w = gid_1 / (INPUT0_SIZE_Y * INPUT0_SIZE_Z);
#endif
    const uint f = (uint)get_global_id(2) % INPUT0_FEATURE_NUM;
    const uint b = (uint)get_global_id(2) / INPUT0_FEATURE_NUM;

    const MAKE_VECTOR_TYPE(INPUT0_TYPE, VEC_SIZE) data = CAT(vload, VEC_SIZE)(0, input + IN_IDX);
    CAT(vstore, VEC_SIZE)(data, 0, output + OUT_IDX);
}

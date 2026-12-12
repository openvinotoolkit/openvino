// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

#if OUTPUT_DIMS == 5
    #define INPUT_0 DECODE_INPUT0_COMPUTE_TYPE(input0[INPUT0_GET_INDEX_SAFE(b, f, z, y, x)])
    #define INPUT_1 DECODE_INPUT1_COMPUTE_TYPE(input1[INPUT1_GET_INDEX_SAFE(b, f, z, y, x)])
    #define INPUT_2 DECODE_INPUT2_COMPUTE_TYPE(input2[INPUT2_GET_INDEX_SAFE(b, f, z, y, x)])
#elif OUTPUT_DIMS == 4
    #define INPUT_0 DECODE_INPUT0_COMPUTE_TYPE(input0[INPUT0_GET_INDEX_SAFE(b, f, y, x)])
    #define INPUT_1 DECODE_INPUT1_COMPUTE_TYPE(input1[INPUT1_GET_INDEX_SAFE(b, f, y, x)])
    #define INPUT_2 DECODE_INPUT2_COMPUTE_TYPE(input2[INPUT2_GET_INDEX_SAFE(b, f, y, x)])
#endif

KERNEL(select)(
    OPTIONAL_SHAPE_INFO_ARG
    INPUTS_DECLS
    __global OUTPUT_TYPE* output
#if HAS_FUSED_OPS_DECLS
    , FUSED_OPS_DECLS
#endif
)
{
    const uint x = (uint)get_global_id(0);
#if OUTPUT_DIMS == 5
    const uint yz  = (uint)get_global_id(1);
    const uint y = yz % OUTPUT_SIZE_Y;
    const uint z = yz / OUTPUT_SIZE_Y;
#elif OUTPUT_DIMS == 4
    const uint y  = (uint)get_global_id(1);
#endif
    const uint bf = (uint)get_global_id(2);
    const uint b = bf % OUTPUT_BATCH_NUM;
    const uint f = bf / OUTPUT_BATCH_NUM;

#if OUTPUT_DIMS == 5
    uint output_offset = OUTPUT_GET_INDEX(b, f, z, y, x);
#elif OUTPUT_DIMS == 4
    uint output_offset = OUTPUT_GET_INDEX(b, f, y, x);
#endif

#if HAS_FUSED_OPS
    // The fused ops take the select result in the compute type of the then/else inputs.
    INPUT1_COMPUTE_TYPE res = select(INPUT_2, INPUT_1, MASK);
    FUSED_OPS;
    output[output_offset] = FUSED_OPS_RESULT;
#else
    #if INPUT1_IS_FP && !OUTPUT_IS_FP
     const OUTPUT_COMPUTE_TYPE res = TO_OUTPUT_COMPUTE_TYPE(convert_long(select(INPUT_2, INPUT_1, MASK)));
    #else
     const OUTPUT_COMPUTE_TYPE res = TO_OUTPUT_COMPUTE_TYPE(select(INPUT_2, INPUT_1, MASK));
    #endif

    output[output_offset] = TO_OUTPUT_TYPE(res);
#endif
}

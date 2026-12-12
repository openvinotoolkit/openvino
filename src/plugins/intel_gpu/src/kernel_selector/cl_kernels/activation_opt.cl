// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

KERNEL(activation)(
    OPTIONAL_SHAPE_INFO_ARG
    __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output
#if HAS_FUSED_OPS_DECLS
    , FUSED_OPS_DECLS
#endif
    )
{
    const size_t x = (size_t)get_global_id(0) * NUM_COLS_WI;
    size_t input_offset  = x + INPUT0_OFFSET;
    size_t output_offset = x + OUTPUT_OFFSET;

    typedef CAT(INPUT0_TYPE, 4) input_t;
    typedef CAT(INPUT0_COMPUTE_TYPE, 4) input_compute_t;
    typedef CAT(OUTPUT_TYPE, 4) output_t;

    input_t v = vload4(0, input + input_offset);

    input_compute_t v_compute = ACTIVATION_KERNEL(DECODE_INPUT0_COMPUTE_VECTOR_TYPE(v, 4), ACTIVATION_PARAMS_KERNEL);

#if HAS_FUSED_OPS
    output_t result;
    v = TO_INPUT0_VECTOR_TYPE(v_compute, 4);
    #if !CAN_USE_VECTOR
        for (int i = 0; i < 4; i++) {
            FUSED_OPS_SCALAR;
            result[i] = FUSED_OPS_RESULT_SCALAR;
        }
    #else
        FUSED_OPS_VECTOR;
        result = FUSED_OPS_RESULT_VECTOR;
    #endif
    vstore4(result, 0, output + output_offset);
#else
    output_t out_val = TO_OUTPUT_VECTOR_TYPE(v_compute, 4);
    vstore4(out_val, 0, output + output_offset);
#endif
}

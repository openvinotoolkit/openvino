// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#define SUM_MODE 1
#define PROD_MODE 2
#define MIN_MODE 3
#define MAX_MODE 4
#define MEAN_MODE 5

#define FP_SCALE     65504.0f
#define FP_SCALE_MAX 2147483648.0f
#define FP_SCALE_MIN (-FP_SCALE_MAX)

#define GET_INPUT_INDEX(idx_order)   INPUT0_GET_INDEX(idx_order)
#define GET_INDICES_INDEX(idx_order) INPUT1_GET_INDEX(idx_order)
#define GET_UPDATES_INDEX(idx_order) INPUT2_GET_INDEX(idx_order)
#define GET_OUTPUT_INDEX(idx_order)  OUTPUT_GET_INDEX(idx_order)

#if AXIS_VALUE == 0
    #define AXIS_SIZE           INPUT0_BATCH_NUM
    #define ASSIGN_INDEX(index) b = (index)
#elif AXIS_VALUE == 1
    #define AXIS_SIZE           INPUT0_FEATURE_NUM
    #define ASSIGN_INDEX(index) f = (index)
#endif
#if OUTPUT_DIMS == 4
    #define ORDER b, f, y, x
    #if AXIS_VALUE == 2
        #define AXIS_SIZE           INPUT0_SIZE_Y
        #define ASSIGN_INDEX(index) y = (index)
    #elif AXIS_VALUE == 3
        #define AXIS_SIZE           INPUT0_SIZE_X
        #define ASSIGN_INDEX(index) x = (index)
    #endif
#elif OUTPUT_DIMS == 5
    #define ORDER b, f, z, y, x
    #if AXIS_VALUE == 2
        #define AXIS_SIZE           INPUT0_SIZE_Z
        #define ASSIGN_INDEX(index) z = (index)
    #elif AXIS_VALUE == 3
        #define AXIS_SIZE           INPUT0_SIZE_Y
        #define ASSIGN_INDEX(index) y = (index)
    #elif AXIS_VALUE == 4
        #define AXIS_SIZE           INPUT0_SIZE_X
        #define ASSIGN_INDEX(index) x = (index)
    #endif
#elif OUTPUT_DIMS == 6
    #define ORDER b, f, w, z, y, x
    #if AXIS_VALUE == 2
        #define AXIS_SIZE           INPUT0_SIZE_W
        #define ASSIGN_INDEX(index) w = (index)
    #elif AXIS_VALUE == 3
        #define AXIS_SIZE           INPUT0_SIZE_Z
        #define ASSIGN_INDEX(index) z = (index)
    #elif AXIS_VALUE == 4
        #define AXIS_SIZE           INPUT0_SIZE_Y
        #define ASSIGN_INDEX(index) y = (index)
    #elif AXIS_VALUE == 5
        #define AXIS_SIZE           INPUT0_SIZE_X
        #define ASSIGN_INDEX(index) x = (index)
    #endif
#else
    #error "Unsupported OUTPUT_DIMS in scatter_elements_update_common"
#endif

// Floor division matching ov::reference (FE_DOWNWARD) for integer MEAN reduction.
inline int FUNC(scatter_int_floor_div)(int total, int denom) {
    int q = total / denom;
    if (total % denom < 0) {
        q -= 1;
    }
    return q;
}

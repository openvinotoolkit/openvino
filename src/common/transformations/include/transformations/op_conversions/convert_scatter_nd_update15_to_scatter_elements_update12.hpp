// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov::pass {
class TRANSFORMATIONS_API ConvertScatterNDUpdate15ToScatterElementsUpdate12;
}  // namespace ov::pass

/**
 * @ingroup ov_transformation_common_api
 * @brief Converts ScatterNDUpdate-15 with a reduction to ScatterElementsUpdate-12 on a 2-D view of the data.
 *
 * ScatterNDUpdate-15 without a reduction is converted to ScatterNDUpdate-3 by
 * ConvertScatterNDUpdate15ToScatterNDUpdate3. This pass gives plugins without ScatterNDUpdate-15 reductions a way
 * to run them: the k indexed dimensions of the data are flattened into rows and every index tuple becomes a row
 * number, so the scatter becomes a ScatterElementsUpdate-12 along axis 0 with use_init_val.
 *
 * Before:                                   After (data [D0..Dk-1, T...], indices [N..., k]):
 *
 *   data   indices  updates                   data            indices                    updates
 *     │       │        │                        │                │                          │
 *     │       │        │                  ┌─────┴─────┐  ┌───────┴────────┐          ┌──────┴──────┐
 *     │       │        │                  │  Reshape  │  │ normalize < 0, │          │   Reshape   │
 *     │       │        │                  │[D0*..*Dk-1│  │ dot strides of │          │[-1, prod(T)]│
 *     │       │        │                  │ ,prod(T)] │  │ D0..Dk-1, rows │          └──────┬──────┘
 *     │       │        │                  └─────┬─────┘  │  -> [-1, 1]    │                 │
 *     │       │        │                        │        └───────┬────────┘                 │
 *     │       │        │                        │           ┌────┴────┐                     │
 *     │       │        │                        │           │Broadcast│ to the updates view │
 *     │       │        │                        │           └────┬────┘                     │
 *   ┌─┴───────┴────────┴─┐                    ┌─┴────────────────┴──────────────────────────┴─┐
 *   │ScatterNDUpdate-15  │                    │ ScatterElementsUpdate-12 (axis 0, use_init_val) │
 *   │ (reduction != none)│                    └───────────────────────┬─────────────────────────┘
 *   └────────────────────┘                                    ┌───────┴──────┐
 *                                                             │Reshape(shape)│
 *                                                             └──────────────┘
 *
 * The rows are computed in i64. Boolean SUM/PROD (logical or/and) are expressed as MAX/MIN, which are the same on
 * booleans and do not depend on how a plugin stores them. SUB is a SUM of the negated updates and is converted only
 * for floating-point and signed integer data (boolean SUB is xor). The data rank and the index depth k must be
 * static, because they decide which dimensions are flattened, and k must be positive (k == 0 updates the whole
 * data per index tuple); the dimension values may be dynamic.
 *
 * Index components outside [-D_i, D_i - 1] are not detected per dimension: after linearization they address
 * another row (or an out-of-range row, which ScatterElementsUpdate-12 rejects). Plugins that implement
 * ScatterNDUpdate-15 reductions natively should disable the pass.
 */
class ov::pass::ConvertScatterNDUpdate15ToScatterElementsUpdate12 : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ConvertScatterNDUpdate15ToScatterElementsUpdate12");
    ConvertScatterNDUpdate15ToScatterElementsUpdate12();
};

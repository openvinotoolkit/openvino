// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/**
 * @brief Splits integer CumSum along a long or dynamic axis into a two-level blocked scan.
 *
 * Integer CumSum on GPU runs on cum_sum_ref, where each output element scans from the start of
 * the axis in O(N^2) total work. Reshaping the padded axis into [num_blocks, effective_block]
 * reduces the work to an in-block scan of length effective_block plus an inter-block scan of
 * length num_blocks. When the axis minimum length is below block_size, effective_block is
 * clamped to min(max(axis_len, 1), block_size) so short runtime inputs are not padded up to
 * block_size.
 *
 * Before:
 *
 *     Data     Axis
 *       \       /
 *      ┌─┴─────┴─┐
 *      │ CumSum  │
 *      └────┬────┘
 *           │
 *
 * After (with optional outer/inner dimension flattening omitted):
 *
 *                 Data
 *                  │
 *               ┌──┴──┐
 *               │ Pad │  (pads scan axis to a multiple of effective_block; 0 when axis_len <= block_size)
 *               └──┬──┘
 *                  │
 *              ┌───┴───┐
 *              │Reshape│  -> [..., num_blocks, effective_block, ...]
 *              └─┬───┬─┘
 *                │   │ (exclusive only: edge element Slice)
 *         ┌──────┴┐  │
 *         │CumSum │  │  (in-block scan, same exclusive/reverse)
 *         └─┬───┬─┘  │
 *           │ ┌─┴────┴┐
 *           │ │ Slice │  (+ Add when exclusive -> block_total)
 *           │ └───┬───┘
 *           │ ┌───┴───┐
 *           │ │CumSum │  (exclusive inter-block scan -> block_offset)
 *           │ └───┬───┘
 *           └─┐ ┌─┘
 *            ┌┴─┴┐
 *            │Add│
 *            └─┬─┘
 *          ┌───┴───┐
 *          │Reshape│
 *          └───┬───┘
 *           ┌──┴──┐
 *           │Slice│  -> original axis_len
 *           └─────┘
 *
 * Applied when:
 *  - the input has a non-constant integer type matched by the pass and static rank in [1, 6] (the GPU CumSum
 *    formats) with no static zero dimension;
 *  - the axis input folds to a valid constant scalar/1-element axis;
 *  - the scan dimension has no upper bound or its upper bound exceeds block_size.
 */
class DecomposeCumSum : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("DecomposeCumSum");
    explicit DecomposeCumSum(int64_t block_size = 256);
};

}  // namespace ov::intel_gpu

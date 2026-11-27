// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>

#include "openvino/core/node_output.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::npuw::detail {

// Match F1 indexed causal, F2 indexed causal with window bounds, F3 padded indexed causal,
// F4a/F4b triangle plus padding (F4b has a redundant lower bound), and F5 additive triangle plus padding.
// Require static shapes and a binary row. Past [0,h) must be contiguous and fully visible.
// Zeros in the stored row are not honoured. Return the F2 window W for runtime checks:
// h+Q<=W and max(position_ids)<W. Unknown forms reject to avoid false acceptance.
// Replacement is valid only after SDPA conversion to HFA. Host fill writes -65504.
bool match_host_mask_template(const ov::Output<ov::Node>& mask,
                              const std::shared_ptr<ov::op::v0::Parameter>& row,
                              int64_t kind,
                              const ov::PartialShape& query_shape,
                              int64_t& f2_window);

}  // namespace ov::npuw::detail

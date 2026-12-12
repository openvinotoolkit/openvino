// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>

#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"

namespace ov::intel_gpu {

// True when `indices` comes from a Broadcast or Tile (optionally followed by Convert) of a source
// with extent 1 on every dimension other than `axis`.
[[nodiscard]] bool has_uniform_indices_along_non_scatter_axes(const ov::Output<ov::Node>& indices, int64_t axis);

}  // namespace ov::intel_gpu

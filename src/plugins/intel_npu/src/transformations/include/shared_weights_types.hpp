// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>
#include <vector>

#include "openvino/op/constant.hpp"
#include "openvino/runtime/aligned_buffer.hpp"

namespace ov {
namespace weight_sharing {
struct Context;
}
namespace intel_npu {
namespace transformations {

using SharedConstant = std::shared_ptr<ov::op::v0::Constant>;
using PartitionedConstants = std::vector<std::vector<SharedConstant>>;
using SharedSourceAndConstants = std::pair<std::shared_ptr<ov::AlignedBuffer>, std::vector<SharedConstant>>;
using SharedSourcesWithConstants = std::vector<SharedSourceAndConstants>;

struct SharedWeightsResult {
    std::vector<std::shared_ptr<ov::AlignedBuffer>> sources;
    std::shared_ptr<ov::weight_sharing::Context> context;
};

}  // namespace transformations
}  // namespace intel_npu
}  // namespace ov
// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

namespace cldnn {
struct network;
}

namespace ov::intel_gpu::ocl::moe {
class LookaheadContext;

class LookaheadRegistry {
public:
    static std::shared_ptr<LookaheadContext> acquire(cldnn::network& network);
};
}  // namespace ov::intel_gpu::ocl::moe
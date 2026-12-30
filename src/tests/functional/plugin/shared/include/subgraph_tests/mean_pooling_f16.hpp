// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>

#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/subgraph/mean_pooling_f16.hpp"

namespace ov {
namespace test {

TEST_P(MeanPoolingF16Test, CompareWithRefs) {
    // without native f16 support the device infers in f32, which does not cover the f16 accumulation
    const auto capabilities = core->get_property(targetDevice, ov::device::capabilities);
    if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::FP16) == capabilities.end()) {
        GTEST_SKIP() << "f16 inference precision is not supported on this device";
    }
    run();
}

}  // namespace test
}  // namespace ov

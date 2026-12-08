// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "shared_test_classes/subgraph/stacked_weighted_sum.hpp"

namespace ov {
namespace test {

TEST_P(StackedWeightedSum, CompareWithRefs) {
    run();
    check_weighted_sums_fused();
}

}  // namespace test
}  // namespace ov

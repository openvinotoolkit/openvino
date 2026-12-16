// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "shared_test_classes/single_op/paged_gated_delta_net.hpp"

namespace ov::test {

TEST_P(PagedGatedDeltaNetLayerTest, Inference) {
    run();
}

TEST_P(PagedGatedDeltaNetPerKeyGateLayerTest, Inference) {
    run();
}

}  // namespace ov::test

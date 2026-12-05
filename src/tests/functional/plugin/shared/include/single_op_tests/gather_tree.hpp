// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "shared_test_classes/single_op/gather_tree.hpp"

namespace ov {
namespace test {
TEST_P(GatherTreeLayerTest, Inference) {
    run();
};

TEST_P(GatherTreeZeroSeqLenLayerTest, Inference) {
    run_with_reused_request();
};
} // namespace test
} // namespace ov

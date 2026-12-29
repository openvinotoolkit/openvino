// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "shared_test_classes/subgraph/activations_scaling.hpp"

namespace ov::test {

TEST_P(ActivationsScalingResidualRMS, Inference) {
    run();
}

TEST_P(ActivationsScalingResidualRMS, Inference_cached) {
    run_cached();
}

TEST_P(ActivationsScalingQKV, Inference) {
    run();
}

TEST_P(ActivationsScalingQKV, Inference_cached) {
    run_cached();
}

TEST_P(ActivationsScalingFeatureAxisRMS, Inference) {
    run();
}

TEST_P(ActivationsScalingF32Norm, Inference) {
    run();
}

TEST_P(ActivationsScalingFakeQuantizeSDPA, Inference) {
    run();
}

}  // namespace ov::test

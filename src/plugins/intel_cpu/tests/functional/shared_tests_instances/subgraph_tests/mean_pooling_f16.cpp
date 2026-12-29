// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "subgraph_tests/mean_pooling_f16.hpp"

using namespace ov::test;

namespace {

INSTANTIATE_TEST_SUITE_P(smoke_MeanPoolingF16,
                         MeanPoolingF16Test,
                         ::testing::Combine(::testing::Values(2048, 4096),
                                            ::testing::Values(MeanPoolingForm::MASKED,
                                                              MeanPoolingForm::MASKED_F32,
                                                              MeanPoolingForm::MASKED_F32_CLAMPED,
                                                              MeanPoolingForm::STATIC),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         MeanPoolingF16Test::getTestCaseName);

}  // namespace

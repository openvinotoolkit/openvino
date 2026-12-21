// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include <string>
#include <vector>

namespace ov::frontend::onnx::transform {

static const std::vector<std::string> legacy_ops_to_fixup = {"DeformableConv2D",
                                                             "DetectionOutput",
                                                             "ExperimentalDetectronDetectionOutput",
                                                             "ExperimentalDetectronGenerateProposalsSingleImage",
                                                             "ExperimentalDetectronGroupNorm",
                                                             "ExperimentalDetectronPriorGridGenerator",
                                                             "ExperimentalDetectronROIFeatureExtractor",
                                                             "ExperimentalDetectronTopKROIs",
                                                             "FakeQuantize",
                                                             "GenerateProposals",
                                                             "GroupNorm",
                                                             "Normalize",
                                                             "PriorBox",
                                                             "PriorBoxClustered"};

}  // namespace ov::frontend::onnx::transform

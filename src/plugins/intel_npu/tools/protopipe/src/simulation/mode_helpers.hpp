//
// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <vector>

#include <opencv2/core/mat.hpp>
#include <opencv2/gapi/util/optional.hpp>

#include "result.hpp"
#include "scenario/criterion.hpp"
#include "simulation/computation_builder.hpp"  // Dump
#include "simulation/failed_iter.hpp"

// Helpers shared by the reference, validation and accuracy modes.

// Defined in reference_mode.cpp
void updateCriterion(ITermCriterion::Ptr* criterion, cv::util::optional<uint64_t> required_num_iterations);
void dumpIterOutput(const cv::Mat& mat, const Dump& dump, const size_t iter);

// Defined in validation_mode.cpp
Result reportValidationResult(const std::vector<FailedIter>& failed_iters, const size_t total_iters);

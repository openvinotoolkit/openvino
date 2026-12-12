// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "intel_gpu/runtime/device_info.hpp"
#include "intel_gpu/runtime/format.hpp"

namespace ov::intel_gpu {

enum class ChannelName : uint8_t { X = 0, Y = 1, Z = 2, W = 3, U = 4, V = 5, FEATURE = 6, BATCH = 7, IFM = 8, OFM = 9, G = 10, UNKNOWN = 11 };

// Maximum number of work-items along dimension `dim` (0, 1 or 2) of a work-group. Some devices limit each dimension
// separately (CUDA allows at most 64 along z), so a local size within max_work_group_size can still be unlaunchable.
// Returns the per-dimension limit capped by max_work_group_size, or max_work_group_size alone when the per-dimension
// limit is unknown, and is never below 1 (the same as kernel_selector's EngineInfo::GetMaxWorkItemSize()).
size_t get_max_work_item_size(const cldnn::device_info& info, size_t dim);

// Throws when the local size `lws` of kernel `kernel_id` exceeds a work-group limit of the device: the per-dimension
// limits (get_max_work_item_size) or max_work_group_size. An empty lws, which leaves the work-group size to the
// runtime, is not checked, nor is one holding a 0: that is invalid in a dimension with work-items, not a size the
// runtime chooses, and is left to the backend to report. It is the ocl_v2 counterpart of kernel_selector's
// KernelBase::CheckDispatchData(), limited to the limits every device enforces: OpenCL 2.0 allows a global size that
// the local size does not divide.
void check_work_group_limits(const std::string& kernel_id, const std::vector<size_t>& lws, const cldnn::device_info& info);

std::vector<size_t> get_optimal_lws(const std::vector<size_t>& gws,
                                    const cldnn::device_info& info,
                                    cldnn::format::type input_fmt = cldnn::format::bfyx,
                                    cldnn::format::type output_fmt = cldnn::format::bfyx,
                                    const std::vector<std::vector<ChannelName>>& dims_by_gws = {{ChannelName::X, ChannelName::Y},
                                                                                                {ChannelName::FEATURE},
                                                                                                {ChannelName::BATCH}});

}  // namespace ov::intel_gpu

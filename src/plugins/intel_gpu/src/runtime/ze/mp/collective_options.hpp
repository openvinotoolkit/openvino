// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "openvino/runtime/properties.hpp"

namespace cldnn {
namespace ze {
namespace mp {

/// Tuning and diagnostics of the collectives, resolved from the GPU_MP_* options when an MP context is created.
struct CollectiveOptions {
    bool enable_halving = true;
    uint64_t halving_max_bytes = 256 * 1024;
    bool force_sync_collective = false;
    bool skip_collective = false;
    /// Compare a checksum of every rank's AllReduce output across the ranks.
    bool validate_allreduce_output = false;
    bool profiling_host = false;
    bool profiling_device = false;
    std::size_t dump_period = 0;  ///< collectives between two reports; 0 when profiling is off
    /// Directory of the per-call CSV of what is profiled; empty: none.
    std::string profiling_csv_dir;
    ov::log::Level verbosity = ov::log::Level::NO;
};

}  // namespace mp
}  // namespace ze
}  // namespace cldnn

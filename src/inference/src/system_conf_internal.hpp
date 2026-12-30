// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <vector>

namespace ov {

struct TbbCoreKindTopology {
    std::vector<int> presence;
    std::vector<int> frequency_group_counts;
};

TbbCoreKindTopology get_tbb_core_kind_topology();

}  // namespace ov

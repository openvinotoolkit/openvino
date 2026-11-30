// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/rt_info/precision_boundary.hpp"

void ov::mark_as_precision_boundary(const std::shared_ptr<Node>& node) {
    auto& rt_info = node->get_rt_info();
    rt_info[PrecisionBoundary::get_type_info_static()] = PrecisionBoundary{};
}

bool ov::is_precision_boundary(const std::shared_ptr<const Node>& node) {
    const auto& rt_info = node->get_rt_info();
    return rt_info.count(PrecisionBoundary::get_type_info_static());
}

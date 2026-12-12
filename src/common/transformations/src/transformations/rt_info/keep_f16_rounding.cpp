// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/rt_info/keep_f16_rounding.hpp"

void ov::mark_keep_f16_rounding(const std::shared_ptr<Node>& node) {
    node->get_rt_info()[KeepF16Rounding::get_type_info_static()] = KeepF16Rounding{};
}

bool ov::is_keep_f16_rounding(const std::shared_ptr<const Node>& node) {
    return node->get_rt_info().count(KeepF16Rounding::get_type_info_static()) != 0;
}

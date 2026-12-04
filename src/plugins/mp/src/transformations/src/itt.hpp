// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/cc/pass/itt.hpp"
#include "openvino/itt.hpp"

namespace ov {
namespace mp {
namespace tp {
namespace itt {
namespace domains {
OV_ITT_DOMAIN(tp_transforms, "ov::mp::tp::transforms");
}  // namespace domains
}  // namespace itt
}  // namespace tp
}  // namespace mp
}  // namespace ov

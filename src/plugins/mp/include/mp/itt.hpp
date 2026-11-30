// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief ITT domains of the MP plugin. The transformations' (ov::mp::transforms) live with them, the collectives'
 *        (ov::mp::collective) in the device plugin.
 * @file itt.hpp
 */

#pragma once

#include "openvino/itt.hpp"

namespace ov {
namespace mp {
namespace itt {
namespace domains {
OV_ITT_DOMAIN(mp_plugin, "ov::mp::plugin");
OV_ITT_DOMAIN(mp_inference, "ov::mp::inference");
}  // namespace domains
}  // namespace itt
}  // namespace mp
}  // namespace ov

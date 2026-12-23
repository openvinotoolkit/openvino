// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "mp/communication_backend.hpp"

namespace cldnn {
namespace ze {
namespace mp {

/// The communication backend of peer copies between the devices of one Level Zero context.
inline constexpr const char* l0_p2p_backend = "L0_P2P";

/// The L0_P2P backend, as the registry of cldnn::mp lists it.
const cldnn::mp::Backend& l0_p2p();

}  // namespace mp
}  // namespace ze
}  // namespace cldnn

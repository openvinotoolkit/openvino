// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_npu/utils/zero/zero_context.hpp"
#include "intel_npu/utils/zero/zero_driver.hpp"

namespace intel_npu {

/**
 * @brief Forwarding header, kept while the users move to ZeroDriver and ZeroContext.
 * The holder was split: the driver search and the extension negotiation are in ZeroDriver, the context, the device
 * and the memory registry are in ZeroContext.
 */
using ZeroInitStructsHolder = ZeroContext;

}  // namespace intel_npu

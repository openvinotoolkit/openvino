// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "megakernel/graph_device.hpp"

namespace intel_npu::megakernel {

// The NPU: each kernel is compiled once into a one-op ExternalKernel graph by the NPU compiler, through `core`, and
// launched through the Generic Compute kernel wrapper.
DeviceFactory gcNpuDeviceFactory(ov::ICore* core);

}  // namespace intel_npu::megakernel

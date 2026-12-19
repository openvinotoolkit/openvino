// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

// clang-format off
// iplugin.hpp before icore.hpp: the two include each other and ov::ICore is declared on iplugin's path
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/icore.hpp"
// clang-format on
#include "megakernel/device/graph_device.hpp"

namespace intel_npu::megakernel {

// The NPU: each kernel is compiled once into a one-op ExternalKernel graph by the NPU compiler, through `core`, and
// launched with a list of device addresses (launch ABI compiler_list_v1, launch_abi.hpp). `turbo` compiles the kernel
// graphs with NPU_TURBO.
DeviceFactory npuDeviceFactory(ov::ICore* core, bool turbo = false);

}  // namespace intel_npu::megakernel

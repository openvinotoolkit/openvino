// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "megakernel/contracts/kernel_contract.hpp"

namespace intel_npu::megakernel {

// The contract the package's kernels follow. There is one, the layer-table contract (contracts/table/).
std::unique_ptr<KernelContract> makeContract(Package& package, const Allocate& allocate);

}  // namespace intel_npu::megakernel

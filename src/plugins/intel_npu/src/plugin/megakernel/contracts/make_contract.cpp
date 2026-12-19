// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "megakernel/contracts/make_contract.hpp"

#include "megakernel/contracts/table/table_contract.hpp"

namespace intel_npu::megakernel {

std::unique_ptr<KernelContract> makeContract(Package& package, const Allocate& allocate) {
    return std::make_unique<TableContract>(package, allocate);
}

}  // namespace intel_npu::megakernel

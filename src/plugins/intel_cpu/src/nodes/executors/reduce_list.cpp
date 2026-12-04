// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "reduce_list.hpp"

#include <vector>

#include "utils/arch_macros.h"

#if defined(OV_CPU_WITH_ACL) || defined(OPENVINO_ARCH_ARM64)
#    include <memory>

#    include "nodes/executors/executor.hpp"
#endif
#if defined(OPENVINO_ARCH_ARM64)
#    include "nodes/executors/aarch64/reduce_f16.hpp"
#endif
#if defined(OV_CPU_WITH_ACL)
#    include "nodes/executors/acl/acl_reduce.hpp"
#endif

namespace ov::intel_cpu {

const std::vector<ReduceExecutorDesc>& getReduceExecutorsList() {
    // The f16 executor takes the f16 reductions that accumulate, in f32; ACL rejects the f16 Sum, Mean and Prod (it
    // accumulates them in f16) and has no L1 or L2 (see AclReduceExecutorBuilder::isSupported).
    static std::vector<ReduceExecutorDesc> descs = {
        OV_CPU_INSTANCE_ARM64(ExecutorType::Common, std::make_shared<AArch64ReduceF16ExecutorBuilder>())
            OV_CPU_INSTANCE_ACL(ExecutorType::Acl, std::make_shared<AclReduceExecutorBuilder>())};

    return descs;
}

}  // namespace ov::intel_cpu

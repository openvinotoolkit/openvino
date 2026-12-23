// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/primitives/vl_sdpa.hpp"
#include "registry.hpp"
#include "primitive_inst.h"

#if OV_GPU_WITH_OCL
    #include "impls/ocl_v2/sdpa/vl_sdpa_ocl.hpp"
#endif

#if OV_GPU_WITH_CM
    #include "impls/cm/vl_sdpa_opt.hpp"
#endif

namespace ov::intel_gpu {

using namespace cldnn;

const std::vector<std::shared_ptr<cldnn::ImplementationManager>>& Registry<vl_sdpa>::get_implementations() {
    // sdpa_ocl first; CM keeps what it refuses (VLSDPAOcl::supported()).
    static const std::vector<std::shared_ptr<ImplementationManager>> impls = {
        OV_GPU_CREATE_INSTANCE_OCL(ocl::VLSDPAOcl, shape_types::any)
        OV_GPU_CREATE_INSTANCE_CM(cm::VLSDPAOptImplementationManager, shape_types::any)
    };

    return impls;
}

} // namespace ov::intel_gpu

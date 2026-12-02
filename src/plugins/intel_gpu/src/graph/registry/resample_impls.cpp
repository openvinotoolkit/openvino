// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "registry.hpp"
#include "intel_gpu/primitives/resample.hpp"
#include "resample_inst.h"

#include <algorithm>

namespace ov::intel_gpu {

using namespace cldnn;

const std::vector<std::shared_ptr<cldnn::ImplementationManager>>& Registry<resample>::get_implementations() {
    static const std::vector<std::shared_ptr<ImplementationManager>> impls = {
        OV_GPU_GET_INSTANCE_OCL(resample, shape_types::static_shape)
        OV_GPU_GET_INSTANCE_OCL(resample, shape_types::dynamic_shape,
            [](const program_node& node) {
                // Mirrors the shape-agnostic checks in ResampleKernelBase::Validate(): if the kernel rejected the node
                // at build time, the runtime would fall back to a shape-specific kernel posing as the dynamic impl.
                using Op = resample::InterpolateOp;
                const auto& prim = node.as<resample>().get_primitive();
                if (prim->operation_type != Op::InterpolateMode::NEAREST && prim->operation_type != Op::InterpolateMode::LINEAR)
                    return false;
                if (prim->shape_calc_mode != Op::ShapeCalcMode::SCALES || prim->scales.empty() || prim->scales.size() != prim->axes.size())
                    return false;
                auto has_pad = [](const std::vector<size_t>& pads) {
                    return std::any_of(pads.begin(), pads.end(), [](size_t p) { return p != 0; });
                };
                if (has_pad(prim->pads_begin) || has_pad(prim->pads_end))
                    return false;
                if (std::any_of(prim->axes.begin(), prim->axes.end(), [](int64_t axis) { return axis == 0 || axis == 1; }))
                    return false;
                const auto& out_pshape = node.get_output_layout().get_partial_shape();
                return out_pshape.rank().is_static() && out_pshape.size() > 1 && out_pshape[1].is_static();
        })
    };

    return impls;
}

}  // namespace ov::intel_gpu

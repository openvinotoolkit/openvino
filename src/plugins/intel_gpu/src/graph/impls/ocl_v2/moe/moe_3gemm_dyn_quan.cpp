// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_3gemm_dyn_quan.hpp"

#include "common_utils/jitter.hpp"
#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "moe_3gemm_base.hpp"
#include "ocl_v2/utils/jitter.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

size_t MoE3GemmDynQuan::get_activation_group_size(const RuntimeParams& params, Projection proj) {
    const auto& exec_config = params.get_program().get_config();
    const uint64_t dyn_quan_group_size = exec_config.get_dynamic_quantization_group_size();
    if (dyn_quan_group_size == 0 || exec_config.get_dynamic_quantization_group_size_max() < dyn_quan_group_size) {
        return 0;
    }
    const auto divides_proj_weights = [&](size_t candidate) {
        if (proj == Projection::DOWN) {
            return get_proj_group_size(params, 2) % candidate == 0;
        }
        return get_proj_group_size(params, 0) % candidate == 0 && get_proj_group_size(params, 1) % candidate == 0;
    };
    for (size_t candidate : {size_t{128}, size_t{64}}) {
        if (candidate <= dyn_quan_group_size && divides_proj_weights(candidate)) {
            return candidate;
        }
    }
    return 0;
}

bool MoE3GemmDynQuan::is_supported(const RuntimeParams& params) {
    const auto& id = params.desc->id;
    if (params.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES)).data_type != ov::element::f16) {
        GPU_DEBUG_TAGGED(TRACE, "dynquan") << id << " turned off: only f16 activations are supported" << std::endl;
        return false;
    }
    const auto& exec_config = params.get_program().get_config();
    const uint64_t dyn_quan_group_size = exec_config.get_dynamic_quantization_group_size();
    if (dyn_quan_group_size == 0) {
        GPU_DEBUG_TAGGED(TRACE, "dynquan") << id << " turned off: dynamic_quantization_group_size is 0" << std::endl;
        return false;
    }
    if (exec_config.get_dynamic_quantization_group_size_max() < dyn_quan_group_size) {
        GPU_DEBUG_TAGGED(TRACE, "dynquan") << id << " turned off: group_size " << dyn_quan_group_size << " is larger than the max "
                                           << exec_config.get_dynamic_quantization_group_size_max() << std::endl;
        return false;
    }
    const auto has_activation_group = [&](Projection proj) {
        if (get_activation_group_size(params, proj) != 0) {
            return true;
        }
        if (proj == Projection::DOWN) {
            GPU_DEBUG_TAGGED(TRACE, "dynquan") << id << " turned off: no activation group of 128 or 64 values that is at most group_size "
                                               << dyn_quan_group_size << " divides the down weight group of " << get_proj_group_size(params, 2) << std::endl;
        } else {
            GPU_DEBUG_TAGGED(TRACE, "dynquan") << id << " turned off: no activation group of 128 or 64 values that is at most group_size "
                                               << dyn_quan_group_size << " divides the gate/up weight groups of " << get_proj_group_size(params, 0) << "/"
                                               << get_proj_group_size(params, 1) << std::endl;
        }
        return false;
    };
    return has_activation_group(Projection::GATE_UP) && has_activation_group(Projection::DOWN);
}

JitConstants MoE3GemmDynQuanQuantize::get_jit_constants(const RuntimeParams& params) const {
    auto jit = KernelGenerator::get_jit_constants(params);
    const size_t group_size = MoE3GemmDynQuan::get_activation_group_size(params, m_proj);
    jit.make("GROUP_SIZE", group_size);
    jit.make("VEC_SIZE", group_size / MoE3GemmDynQuan::SIMD);
    return jit;
}

}  // namespace ov::intel_gpu::ocl

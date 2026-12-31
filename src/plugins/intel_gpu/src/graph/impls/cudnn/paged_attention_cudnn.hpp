// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#pragma once

#include <memory>
#include <vector>

#include "paged_attention_inst.h"
#include "registry/implementation_manager.hpp"

namespace cldnn {
namespace cudnn {

struct PagedAttentionImplementationManager : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("PagedAttentionCudnnImplementationManager")

    PagedAttentionImplementationManager(shape_types shape_type) : ImplementationManager(impl_types::cudnn, shape_type) {}

    std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override;

    bool validate_impl(const program_node& node) const override;
};

}  // namespace cudnn
}  // namespace cldnn

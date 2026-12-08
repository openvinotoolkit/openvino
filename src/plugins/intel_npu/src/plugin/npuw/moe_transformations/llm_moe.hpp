// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/core/model.hpp"

namespace ov::npuw::moe {

// Collapse the tiled-MoE expert subgraph into MOECompressed ops (MoEHint::FUSED).
// Must run on a still-dynamic model, before ReshapeToStatic. Throws if any expert block remains unfused.
void apply_moe_fusion(const std::shared_ptr<ov::Model>& model);

}  // namespace ov::npuw::moe

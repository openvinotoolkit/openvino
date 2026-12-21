// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "../llm_compiled_model_utils.hpp"
#include "intel_npu/config/config.hpp"
#include "intel_npu/config/npuw.hpp"
#include "openvino/core/any.hpp"
#include "openvino/core/model.hpp"

namespace ov::npuw::moe {

// With fused set, only the expert blocks the FUSED hint can fuse count.
bool is_moe_model(const std::shared_ptr<ov::Model>& model, bool fused = false);
bool is_moe_model(const std::shared_ptr<ov::Model>& model, const ::intel_npu::Config& cfg);

void apply_moe_config(ov::AnyMap& stage_config,
                      ::intel_npu::npuw::llm::MoEHint moe_hint,
                      const std::string& stage_name);

// Collapse the tiled-MoE expert subgraph into MOECompressed ops (MoEHint::FUSED).
// Must run on a still-dynamic model, before ReshapeToStatic. Throws if any expert block remains unfused.
void apply_moe_fusion(const std::shared_ptr<ov::Model>& model);

void fuse_requested_stages(const ::intel_npu::Config& cfg,
                           const std::shared_ptr<ov::Model>& prefill_model,
                           const std::shared_ptr<ov::Model>& generate_model);

void configure_static_stages(::intel_npu::Config& cfg,
                             const std::optional<ov::npuw::util::NPUDesc>& npudesc,
                             const ov::AnyMap& llm_properties,
                             const std::shared_ptr<ov::Model>& prefill_model,
                             const std::vector<std::shared_ptr<ov::Model>>& generate_variants,
                             ov::AnyMap& prefill_config,
                             ov::AnyMap& generate_config);

}  // namespace ov::npuw::moe

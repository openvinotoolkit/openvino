// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <set>
#include <string>

#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"

namespace ov::intel_gpu {

// Decides which constants of a model stay in pinned host memory instead of device memory (see weight_streaming.hpp):
//  - weights of decoder layer modules, chosen so that the constants fit weights_streaming_budget;
//  - large Gather tables, which the GPU reads in place (weights_streaming_host_gather);
//  - every constant of a model matching weights_streaming_host_model_match.
class WeightStreamingPlan {
public:
    // Returns nullptr when none of the weight streaming properties asks for host placement.
    static std::shared_ptr<WeightStreamingPlan> create(const ov::Model& model, const ExecutionConfig& config, cldnn::engine& engine);

    bool keep_on_host(const ov::op::v0::Constant& constant) const;
    // Constants of streamed modules only; host-model and gather tables stay in host memory for good.
    bool streamed_module_constant(const ov::op::v0::Constant& constant) const;

    const std::set<std::string>& streamed_modules() const {
        return m_streamed_modules;
    }

    // True on an integrated GPU with a budget: constants that are not streamed go to usm_device as on a discrete GPU.
    bool forces_device_constants() const {
        return m_force_device_constants;
    }

private:
    WeightStreamingPlan() = default;

    bool host_resident(const ov::op::v0::Constant& constant) const;

    bool m_host_gather = false;
    bool m_host_model = false;
    bool m_force_device_constants = false;
    std::set<std::string> m_streamed_modules;
};

}  // namespace ov::intel_gpu

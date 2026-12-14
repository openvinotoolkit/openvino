// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <optional>

#include "intel_npu/config/config.hpp"
#include "intel_npu/config/options.hpp"
#include "openvino/runtime/properties.hpp"

namespace intel_npu {

/**
 * @brief The subset of the configuration needed to create the command queue of a graph.
 */
struct CommandQueueParams {
    ov::hint::Priority modelPriority = ov::hint::Priority::MEDIUM;
    std::optional<ov::WorkloadType> workloadType = std::nullopt;
    std::optional<ov::QoS> qos = std::nullopt;
    bool turbo = false;
    bool runInferencesSequentially = false;
    bool sharedCommonQueue = false;

    static CommandQueueParams from_config(const Config& config) {
        CommandQueueParams params;
        params.modelPriority = config.get<MODEL_PRIORITY>();
        params.workloadType = config.has<WORKLOAD_TYPE>() ? std::optional(config.get<WORKLOAD_TYPE>()) : std::nullopt;
        params.qos = config.has<QOS>() ? std::optional(config.get<QOS>()) : std::nullopt;
        params.turbo = config.get<TURBO>();
        params.runInferencesSequentially = config.get<RUN_INFERENCES_SEQUENTIALLY>();
        params.sharedCommonQueue = config.get<SHARED_COMMON_QUEUE>();
        return params;
    }
};

}  // namespace intel_npu

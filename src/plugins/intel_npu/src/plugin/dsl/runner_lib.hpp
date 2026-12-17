// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "npudsl_device_ops.h"
#include "npudsl_runner.h"

namespace intel_npu::dsl {

// The model runner linked into the plugin: the entry points of its C API that the plugin uses.
struct RunnerApi {
    int (*model_open)(const char* path, const char* package, npudsl_model** out, char* err, std::size_t errSize);
    int (*model_get_info)(const npudsl_model* model, npudsl_model_info* out);
    void (*model_free)(npudsl_model* model);
    int (*runner_create)(const npudsl_model* model,
                         const npudsl_runner_options* options,
                         npudsl_runner** out,
                         char* err,
                         std::size_t errSize);
    void (*runner_free)(npudsl_runner* runner);
    const char* (*runner_error)(const npudsl_runner* runner);
    int (*runner_load_package)(npudsl_runner* runner, const char* directory);
    int (*runner_prepare)(npudsl_runner* runner);
    std::size_t (*runner_position)(const npudsl_runner* runner);
    int (*runner_can_rewind_to)(const npudsl_runner* runner, std::size_t pos);
    int (*runner_seek)(npudsl_runner* runner, std::size_t pos);
    int (*runner_fill)(npudsl_runner* runner, const std::uint32_t* tokens, std::size_t n, std::size_t pos);
    int (*runner_eval)(npudsl_runner* runner,
                       const std::uint32_t* tokens,
                       std::size_t n,
                       std::size_t pos,
                       float* logits,
                       std::size_t nVocab);
    int (*runner_reset)(npudsl_runner* runner);
};

class RunnerLib final {
public:
    static std::shared_ptr<const RunnerLib> load();

    const RunnerApi& api() const {
        return m_api;
    }

private:
    RunnerLib();

    RunnerApi m_api;
};

}  // namespace intel_npu::dsl

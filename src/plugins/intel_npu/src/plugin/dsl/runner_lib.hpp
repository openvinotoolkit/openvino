// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <filesystem>
#include <memory>

#include "dsl/include/npudsl_runner_api.h"

namespace intel_npu::dsl {

// The model runner library (npudsl), loaded at run time: the plugin needs its C table only, never its build.
class RunnerLib final {
public:
    // The library next to the OpenVINO libraries.
    static std::shared_ptr<const RunnerLib> load();

    const npudsl_runner_api& api() const {
        return *m_api;
    }

private:
    RunnerLib() = default;

    std::shared_ptr<void> m_lib;  // keeps the library loaded as long as a runner may be alive
    const npudsl_runner_api* m_api = nullptr;
};

}  // namespace intel_npu::dsl

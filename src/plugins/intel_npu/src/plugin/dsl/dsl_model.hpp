// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>

#include "dsl/device.hpp"
#include "dsl/runner_lib.hpp"
#include "openvino/core/except.hpp"

namespace intel_npu::dsl {

inline void checkRunner(const RunnerLib& lib, npudsl_runner* runner, int rc, const char* what) {
    if (rc != NPUDSL_OK) {
        OPENVINO_THROW("DSL: ", what, " failed (", rc, "): ", lib.api().runner_error(runner));
    }
}

// A package loaded on the device: the device, the kernels and the weights, once per compiled model. Its sessions are
// the conversations on it.
class DslModel final {
public:
    DslModel(std::shared_ptr<const RunnerLib> lib,
             const std::string& path,
             const std::string& package,
             ov::ICore* core);
    ~DslModel();
    DslModel(const DslModel&) = delete;
    DslModel& operator=(const DslModel&) = delete;

    const RunnerLib& lib() const {
        return *m_lib;
    }
    npudsl_runner* handle() const {
        return m_handle;  // makes the sessions; not used to evaluate
    }
    const npudsl_model_info& info() const {
        return m_info;  // the numbers only: its strings point into the manifest, which is not kept
    }

private:
    std::shared_ptr<const RunnerLib> m_lib;
    npudsl_model_info m_info{};
    std::unique_ptr<DslDevice> m_device;  // after the library, before the runner: destroyed after the runner
    npudsl_runner* m_handle = nullptr;
};

// One conversation on a model: its own KV cache and position. Made, and prepared, with the infer request that owns it.
class DslSession final {
public:
    explicit DslSession(std::shared_ptr<DslModel> model);
    ~DslSession();  // before the model it uses
    DslSession(const DslSession&) = delete;
    DslSession& operator=(const DslSession&) = delete;

    npudsl_runner* handle() const {
        return m_handle;
    }
    const DslModel& model() const {
        return *m_model;
    }
    const RunnerApi& api() const {
        return m_model->lib().api();
    }
    void check(int rc, const char* what) const {
        checkRunner(m_model->lib(), m_handle, rc, what);
    }

private:
    std::shared_ptr<DslModel> m_model;
    npudsl_runner* m_handle = nullptr;
};

}  // namespace intel_npu::dsl

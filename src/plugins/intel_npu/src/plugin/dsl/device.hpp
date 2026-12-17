// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "npudsl_runner_abi.h"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/icore.hpp"

namespace intel_npu::dsl {

struct DeviceSpec {
    std::string deviceKey;    // the platform's device id: the model's device_key
    std::size_t tiles = 0;    // the tiles every kernel launches on (the model's)
    ov::ICore* core = nullptr;  // the host's core: the patched template blobs are loaded through it as NPU models
};

// The NPU as the model runner library sees it (npudsl_device_ops.h, version 2): shared memory with the NPU's view of it, and patched template blobs run as one inference each.
// What a blob contains and how a kernel is launched through it is the library's business, not the plugin's.
class DslDevice final {
public:
    explicit DslDevice(DeviceSpec spec);
    ~DslDevice();
    DslDevice(const DslDevice&) = delete;
    DslDevice& operator=(const DslDevice&) = delete;

    // The table the runner is created with (npudsl_runner_options::device_ctx); valid while this object lives.
    const npudsl_device_ops& ops() const {
        return m_ops;
    }

    class Impl;

private:
    std::unique_ptr<Impl> m_impl;
    npudsl_device_ops m_ops{};
};

}  // namespace intel_npu::dsl

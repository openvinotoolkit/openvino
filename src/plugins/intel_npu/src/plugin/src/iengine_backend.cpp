// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "iengine_backend.hpp"

#include "openvino/core/except.hpp"

namespace intel_npu {

const std::shared_ptr<IDevice> IEngineBackend::getDevice() const {
    OPENVINO_THROW("Default getDevice() not implemented");
}

const std::shared_ptr<IDevice> IEngineBackend::getDevice(const std::string&) const {
    OPENVINO_THROW("Specific device search not implemented");
}

const std::shared_ptr<IDevice> IEngineBackend::getDevice(const ov::AnyMap&) const {
    OPENVINO_THROW("Get device based on params not implemented");
}

const std::vector<std::string> IEngineBackend::getDeviceNames() const {
    OPENVINO_THROW("Get all device names not implemented");
}

std::shared_ptr<IDriver> IEngineBackend::getDriver() const {
    return nullptr;
}

std::shared_ptr<IContext> IEngineBackend::getContext() const {
    return nullptr;
}

void IEngineBackend::registerOptions(OptionsDesc&) const {}

}  // namespace intel_npu

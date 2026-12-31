// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/common/npu.hpp"

#include "intel_npu/common/itt.hpp"
#include "openvino/util/shared_object.hpp"

namespace intel_npu {

const std::shared_ptr<IEngineDevice> IEngineBackend::getDevice() const {
    OPENVINO_THROW("Default getDevice() not implemented");
}

const std::shared_ptr<IEngineDevice> IEngineBackend::getDevice(const std::string&) const {
    OPENVINO_THROW("Specific device search not implemented");
}

const std::shared_ptr<IEngineDevice> IEngineBackend::getDevice(const ov::AnyMap&) const {
    OPENVINO_THROW("Get device based on params not implemented");
}

const std::vector<std::string> IEngineBackend::getDeviceNames() const {
    OPENVINO_THROW("Get all device names not implemented");
}

uint32_t IEngineBackend::getDriverVersion() const {
    OPENVINO_THROW("Get NPU driver version is not supported with this backend");
}

uint32_t IEngineBackend::getGraphExtVersion() const {
    OPENVINO_THROW("Get NPU driver extension version is not supported with this backend");
}

void* IEngineBackend::getContext() const {
    OPENVINO_THROW("Get NPU context is not supported with this backend");
}

void IEngineBackend::registerOptions(OptionsDesc&) const {}

const std::shared_ptr<ZeroInitStructsHolder> IEngineBackend::getInitStructs() const {
    return nullptr;
}

uint64_t IEngineDevice::getAllocMemSize() const {
    OPENVINO_THROW("Get AllocMemSize is not supported");
}

uint64_t IEngineDevice::getTotalMemSize() const {
    OPENVINO_THROW("Get TotalMemSize is not supported");
}

}  // namespace intel_npu

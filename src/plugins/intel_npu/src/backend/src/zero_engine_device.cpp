// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "zero_engine_device.hpp"

#include "intel_npu/common/igraph.hpp"
#include "zero_dynamic_infer_request.hpp"
#include "zero_infer_request.hpp"

using namespace intel_npu;

ZeroEngineDevice::ZeroEngineDevice(const std::shared_ptr<ZeroInitStructsHolder>& initStructs)
    : _initStructs(initStructs),
      _device(initStructs->getZeroDevice()) {}

void* ZeroEngineDevice::getHandle() const {
    return _device->getHandle();
}

std::shared_ptr<IDriver> ZeroEngineDevice::getDriver() const {
    return _device->getDriver();
}

std::string ZeroEngineDevice::getName() const {
    return _device->getName();
}

std::string ZeroEngineDevice::getFullDeviceName() const {
    return _device->getFullDeviceName();
}

IDevice::Uuid ZeroEngineDevice::getUuid() const {
    return _device->getUuid();
}

ov::device::LUID ZeroEngineDevice::getLUID() const {
    return _device->getLUID();
}

uint32_t ZeroEngineDevice::getSubDevId() const {
    return _device->getSubDevId();
}

uint32_t ZeroEngineDevice::getMaxNumSlices() const {
    return _device->getMaxNumSlices();
}

uint64_t ZeroEngineDevice::getAllocMemSize() const {
    return _initStructs->getAllocMemSize();
}

uint64_t ZeroEngineDevice::getTotalMemSize() const {
    return _initStructs->getTotalMemSize();
}

ov::device::PCIInfo ZeroEngineDevice::getPciInfo() const {
    return _device->getPciInfo();
}

std::map<ov::element::Type, float> ZeroEngineDevice::getGops() const {
    return _device->getGops();
}

ov::device::Type ZeroEngineDevice::getDeviceType() const {
    return _device->getDeviceType();
}

uint32_t ZeroEngineDevice::getCommandQueueGroupOrdinal() const {
    return _device->getCommandQueueGroupOrdinal();
}

bool ZeroEngineDevice::isExternalMemoryStandardAllocationSupported() const {
    return _device->isExternalMemoryStandardAllocationSupported();
}

bool ZeroEngineDevice::isExternalMemoryFdWin32Supported() const {
    return _device->isExternalMemoryFdWin32Supported();
}

bool ZeroEngineDevice::isLost() const {
    return _device->isLost();
}

IDevice::CompilerProperties ZeroEngineDevice::getCompilerProperties() const {
    return _device->getCompilerProperties();
}

std::shared_ptr<InferRequest> ZeroEngineDevice::createInferRequest(
    const std::shared_ptr<const ICompiledModel>& compiledModel,
    const Config& config) {
    if (compiledModel->get_graph()->get_kind() == GraphKind::Dynamic) {
        return std::make_shared<ZeroDynamicInferRequest>(_initStructs, compiledModel, config);
    }
    return std::make_shared<ZeroInferRequest>(_initStructs, compiledModel, config);
}

void ZeroEngineDevice::updateInfo(const ov::AnyMap&) {}

bool ZeroEngineDevice::validateCompatibilityDescriptor(const std::string& compatibilityDescriptor) const {
    return _device->validateCompatibilityDescriptor(compatibilityDescriptor);
}

IDevice::DeviceProperties ZeroEngineDevice::getDeviceProperties() const {
    return _device->getDeviceProperties();
}

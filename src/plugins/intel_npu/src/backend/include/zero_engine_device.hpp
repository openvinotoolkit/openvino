// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_npu/common/icompiled_model.hpp"
#include "intel_npu/common/npu.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_device.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"

namespace intel_npu {

/**
 * @brief The device of the backend: it answers through ZeroDevice and the holder, and creates the infer requests.
 */
class ZeroEngineDevice : public IEngineDevice {
public:
    ZeroEngineDevice(const std::shared_ptr<ZeroInitStructsHolder>& initStructs);

    void* getHandle() const override;
    std::shared_ptr<IDriver> getDriver() const override;
    std::string getName() const override;
    std::string getFullDeviceName() const override;
    Uuid getUuid() const override;
    ov::device::LUID getLUID() const override;
    uint32_t getSubDevId() const override;
    uint32_t getMaxNumSlices() const override;
    uint64_t getAllocMemSize() const override;
    uint64_t getTotalMemSize() const override;
    ov::device::PCIInfo getPciInfo() const override;
    std::map<ov::element::Type, float> getGops() const override;
    ov::device::Type getDeviceType() const override;
    uint32_t getCommandQueueGroupOrdinal() const override;
    bool isExternalMemoryStandardAllocationSupported() const override;
    bool isExternalMemoryFdWin32Supported() const override;
    bool isLost() const override;
    CompilerProperties getCompilerProperties() const override;

    std::shared_ptr<InferRequest> createInferRequest(const std::shared_ptr<const ICompiledModel>& compiledModel,
                                                     const Config& config) override;

    void updateInfo(const ov::AnyMap& properties) override;

    bool validateCompatibilityDescriptor(const std::string& compatibilityDescriptor) const override;

    DeviceProperties getDeviceProperties() const override;

    ZeroEngineDevice& operator=(const ZeroEngineDevice&) = delete;
    ZeroEngineDevice(const ZeroEngineDevice&) = delete;

    ~ZeroEngineDevice() = default;

private:
    const std::shared_ptr<ZeroInitStructsHolder> _initStructs;
    const std::shared_ptr<IDevice> _device;
};
}  // namespace intel_npu

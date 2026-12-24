// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <memory>

#include "intel_npu/common/npu.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"

namespace intel_npu {
class ZeroEngineBackend final : public IEngineBackend {
public:
    ZeroEngineBackend();
    ~ZeroEngineBackend() override = default;

    const std::shared_ptr<IEngineDevice> getDevice() const override;
    const std::shared_ptr<IEngineDevice> getDevice(const std::string&) const override;
    const std::string getName() const override {
        return "LEVEL0";
    }
    const std::vector<std::string> getDeviceNames() const override;
    uint32_t getDriverVersion() const override;
    uint32_t getGraphExtVersion() const override;

    bool isCommandQueueExtSupported() const override;
    bool isLUIDExtSupported() const override;
    bool isContextExtSupported() const override;
    bool isCommandQueueQosExtSupported() const override;

    void* getContext() const override;

    void updateInfo(const ov::AnyMap& properties) override;

    const std::shared_ptr<ZeroInitStructsHolder> getInitStructs() const override;

private:
    std::shared_ptr<ZeroInitStructsHolder> _initStruct;

    std::map<std::string, std::shared_ptr<IEngineDevice>> _devices{};
    Logger _logger;
};

}  // namespace intel_npu

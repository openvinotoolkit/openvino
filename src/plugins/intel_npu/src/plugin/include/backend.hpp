// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <memory>

#include "iengine_backend.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"

namespace intel_npu {
class NpuBackend final : public IEngineBackend {
public:
    NpuBackend();
    ~NpuBackend() override = default;

    const std::shared_ptr<IDevice> getDevice() const override;
    const std::shared_ptr<IDevice> getDevice(const std::string&) const override;
    const std::string getName() const override {
        return "LEVEL0";
    }
    const std::vector<std::string> getDeviceNames() const override;

    std::shared_ptr<IContext> getContext() const override;
    std::shared_ptr<IDriver> getDriver() const override;

    void updateInfo(const ov::AnyMap& properties) override;

private:
    std::shared_ptr<ZeroContext> _initStruct;

    std::map<std::string, std::shared_ptr<IDevice>> _devices{};
    Logger _logger;
};

}  // namespace intel_npu

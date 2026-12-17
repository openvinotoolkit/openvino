// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_init.hpp"

#include "intel_npu/utils/zero/zero_utils.hpp"

namespace intel_npu {

ZeroInitStructsHolder::ZeroInitStructsHolder(const ZeroTargetVersions& targets)
    : _driver(std::make_shared<ZeroDriver>(targets)) {
    // Get npu target device
    const auto device_handles = _driver->getDeviceHandles();
    if (device_handles.empty()) {
        OPENVINO_THROW("NPU device wasn't found!");
    }
    _device = std::make_shared<ZeroDevice>(_driver, device_handles.front());

    // Create context - share between the compiler and the backend
    _context = std::make_shared<ZeroContext>(_driver, _driver->getContextExt());
}

const std::shared_ptr<ZeroInitStructsHolder> ZeroInitStructsHolder::getInstance() {
    static std::mutex mutex;
    static std::weak_ptr<ZeroInitStructsHolder> weak_instance;

    std::lock_guard<std::mutex> lock(mutex);
    auto instance = weak_instance.lock();

    if (instance) {
        // Check if device is still valid
        if (instance->_device->isLost()) {
            destroyContextForInstance(instance);
            weak_instance.reset();
            instance.reset();
        }
    }

    if (!instance) {
        instance = std::make_shared<ZeroInitStructsHolder>();
        weak_instance = instance;
    }

    return instance;
}

void ZeroInitStructsHolder::destroyContextForInstance(std::shared_ptr<ZeroInitStructsHolder>& instance) {
    if (!instance) {
        return;
    }

    instance->_context->destroy();
}

}  // namespace intel_npu

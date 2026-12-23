// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>

#include "intel_npu/utils/zero/idriver.hpp"

namespace intel_npu {

/**
 * @brief A level zero context on an NPU driver, described without any level zero type.
 * @details The handle is the native level zero handle behind a plain pointer. It is null once the context is destroyed.
 */
class IContext {
public:
    virtual void* getHandle() const = 0;

    /**
     * @brief The driver this context was created on, it stays alive as long as the context is used.
     */
    virtual std::shared_ptr<IDriver> getDriver() const = 0;

    /**
     * @brief The memory allocated by the driver on the DDR, queried on this context.
     */
    virtual uint64_t getAllocMemSize() const = 0;

    /**
     * @brief The biggest allocation the driver accepts on this context.
     */
    virtual uint64_t getTotalMemSize() const = 0;

    virtual void setOptions(const uint32_t options) = 0;
    virtual void clearOptions(const uint32_t options) = 0;

protected:
    virtual ~IContext() = default;
};

}  // namespace intel_npu

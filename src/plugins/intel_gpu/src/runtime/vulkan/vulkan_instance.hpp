// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <vulkan/vulkan.h>

#include <memory>

namespace cldnn {
namespace vulkan {

class vulkan_instance {
public:
    using ptr = std::shared_ptr<vulkan_instance>;

    // Returns an empty pointer if the Vulkan implementation is unavailable.
    static ptr create();

    vulkan_instance(const vulkan_instance&) = delete;
    vulkan_instance& operator=(const vulkan_instance&) = delete;

    ~vulkan_instance();

    VkInstance get() const {
        return _instance;
    }

private:
    vulkan_instance() = default;

    VkInstance _instance = VK_NULL_HANDLE;
};

}  // namespace vulkan
}  // namespace cldnn

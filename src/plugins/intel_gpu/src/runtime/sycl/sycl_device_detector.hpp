// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#pragma once

#include "intel_gpu/runtime/device.hpp"

#include <cstddef>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cldnn {
namespace sycl {

// Position of a SYCL device in the enumeration. Platforms are sorted by backend priority, so a lower id is preferred.
struct device_candidate_id {
    size_t platform_idx;
    size_t device_idx;

    bool operator==(const device_candidate_id& other) const = default;
};

// What the backend reports about the physical device behind a SYCL device; either part may be missing.
struct device_identity {
    std::optional<ov::device::UUID> uuid;
    std::optional<pci_bus_info> pci_address;
};

// Holds no SYCL objects, so that the candidates can be grouped and tested without devices.
struct device_candidate_info {
    device_candidate_id id;
    device_identity identity;
};

// A device whose configuration check throws is skipped. A device whose identification throws is kept with an empty
// identity, so that its creation is still attempted.
std::vector<device_candidate_info> enumerate_platform_candidates(size_t platform_idx,
                                                                 size_t device_count,
                                                                 const std::function<bool(size_t)>& is_candidate,
                                                                 const std::function<device_identity(size_t)>& identify);

// Groups the candidates exposing the same physical device through different platforms. They match only by both UUID
// and PCI address (cards of one model may share a UUID, a card and its tiles share a PCI address), and a key found
// twice on one platform matches nothing. The candidates must be ordered by id; the first of a group is preferred.
std::vector<std::vector<device_candidate_info>> group_device_candidates(const std::vector<device_candidate_info>& candidates);

// Creates a device per group from the first of its candidates that can be created.
std::vector<device::ptr> create_device_per_group(const std::vector<std::vector<device_candidate_info>>& groups,
                                                 const std::function<device::ptr(const device_candidate_info&)>& create_device);

class sycl_device_detector {
public:
    sycl_device_detector() = default;

    std::map<std::string, device::ptr> get_available_devices(void *user_context, void *user_device, int ctx_device_id = 0, int target_tile_id = -1) const;

private:
    std::vector<device::ptr> create_device_list() const;
    std::vector<device::ptr> create_device_list_from_user_context(void* user_context, int ctx_device_id = 0) const;
    std::vector<device::ptr> create_device_list_from_user_device(void* user_device) const;
};

}  // namespace sycl
}  // namespace cldnn

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <string>

#include "openvino/runtime/core.hpp"

namespace ov::test::mp_mock {

/// Device type of the mock rank devices: a device plugin of the collective contract whose devices
/// MOCK.0 .. MOCK.3 run on the host, with reference kernels, as threads of one process.
inline constexpr const char* device_type = "MOCK";

/// Registers the mock rank devices in `core` as `name`. Without `collectives` the plugin does not implement the
/// collective contract, like a device plugin without model parallelism. Every Core needs it once per name, before
/// it first uses the devices.
void register_devices(ov::Core& core, const std::string& name = device_type, bool collectives = true);

/// How the mock devices behave, the same for every device.
struct Settings {
    uint64_t total_memory = uint64_t{1} << 30;
    /// As much as there is by default, so that the free memory bounds what fits.
    uint64_t max_allocation = uint64_t{1} << 30;
    /// Non-empty: no device group is served, for this reason, like a device whose runtime has no collectives.
    std::string unsupported_reason;
};

/// Applies `settings` until destroyed.
class ScopedSettings {
public:
    explicit ScopedSettings(const Settings& settings);
    ~ScopedSettings();
    ScopedSettings(const ScopedSettings&) = delete;
    ScopedSettings& operator=(const ScopedSettings&) = delete;

private:
    Settings m_previous;
};

}  // namespace ov::test::mp_mock

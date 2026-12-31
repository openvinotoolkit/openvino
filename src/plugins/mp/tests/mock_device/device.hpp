// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "mock_device.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"

namespace ov::test::mp_mock {

inline constexpr size_t device_count = 4;

/// The settings in effect.
Settings settings();

class Device;

/// Device memory taken until destroyed.
class Allocation {
public:
    Allocation(Device& device, uint64_t bytes);
    ~Allocation();
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;

private:
    Device& m_device;
    uint64_t m_bytes;
};

/// One mock device, process-wide like the hardware it stands for.
class Device {
public:
    explicit Device(size_t id);

    size_t id() const {
        return m_id;
    }
    /// "MOCK.<id>", for messages.
    const std::string& name() const {
        return m_name;
    }

    /// Takes `bytes` of the device memory for `what`; throws if the device has not that much free or does not
    /// allocate that much at once.
    std::unique_ptr<Allocation> allocate(uint64_t bytes, const std::string& what);
    ov::mp::internal::DeviceMemory memory() const;

    /// Held for a whole inference: like an in-order queue, the device runs one inference at a time.
    std::mutex& queue() {
        return m_queue;
    }

private:
    friend class Allocation;
    void release(uint64_t bytes);

    size_t m_id;
    std::string m_name;
    mutable std::mutex m_mutex;
    uint64_t m_used = 0;
    std::mutex m_queue;
};

/// The device a device id names, the default one for an empty id, nothing for an id that names none.
std::optional<size_t> find_device(const std::string& id);
/// Throws for an id that names no device.
Device& device(const std::string& id);
Device& device(size_t id);

}  // namespace ov::test::mp_mock

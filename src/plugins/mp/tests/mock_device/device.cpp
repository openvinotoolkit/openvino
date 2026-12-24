// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "device.hpp"

#include <vector>

#include "mock_device.hpp"
#include "openvino/core/except.hpp"

namespace ov::test::mp_mock {
namespace {

std::mutex settings_mutex;
Settings current_settings;

}  // namespace

Settings settings() {
    std::lock_guard<std::mutex> lock(settings_mutex);
    return current_settings;
}

ScopedSettings::ScopedSettings(const Settings& settings) {
    std::lock_guard<std::mutex> lock(settings_mutex);
    m_previous = current_settings;
    current_settings = settings;
}

ScopedSettings::~ScopedSettings() {
    std::lock_guard<std::mutex> lock(settings_mutex);
    current_settings = m_previous;
}

Allocation::Allocation(Device& device, uint64_t bytes) : m_device(device), m_bytes(bytes) {}

Allocation::~Allocation() {
    m_device.release(m_bytes);
}

Device::Device(size_t id) : m_id(id), m_name(std::string(device_type) + "." + std::to_string(id)) {}

std::unique_ptr<Allocation> Device::allocate(uint64_t bytes, const std::string& what) {
    const auto memory = settings();
    std::lock_guard<std::mutex> lock(m_mutex);
    const auto available = memory.total_memory > m_used ? memory.total_memory - m_used : 0;
    OPENVINO_ASSERT(bytes <= memory.max_allocation,
                    "[MOCK] ",
                    m_name,
                    " allocates at most ",
                    memory.max_allocation,
                    " bytes at once, ",
                    what,
                    " needs ",
                    bytes);
    OPENVINO_ASSERT(bytes <= available, "[MOCK] ", m_name, " has ", available, " bytes free, ", what, " needs ", bytes);
    m_used += bytes;
    return std::make_unique<Allocation>(*this, bytes);
}

void Device::release(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_used -= bytes;
}

ov::mp::internal::DeviceMemory Device::memory() const {
    const auto memory = settings();
    std::lock_guard<std::mutex> lock(m_mutex);
    return {memory.total_memory, m_used, memory.max_allocation};
}

std::optional<size_t> find_device(const std::string& id) {
    if (id.empty())
        return 0;
    if (id.size() > 2 || id.find_first_not_of("0123456789") != std::string::npos)
        return std::nullopt;
    const auto index = std::stoul(id);
    if (index >= device_count)
        return std::nullopt;
    return index;
}

Device& device(const std::string& id) {
    const auto index = find_device(id);
    OPENVINO_ASSERT(index.has_value(), "[MOCK] there is no device ", device_type, ".", id);
    return device(*index);
}

Device& device(size_t id) {
    OPENVINO_ASSERT(id < device_count, "[MOCK] there is no device ", device_type, ".", id);
    static const auto devices = [] {
        std::vector<std::unique_ptr<Device>> all;
        for (size_t i = 0; i < device_count; ++i)
            all.push_back(std::make_unique<Device>(i));
        return all;
    }();
    return *devices[id];
}

}  // namespace ov::test::mp_mock

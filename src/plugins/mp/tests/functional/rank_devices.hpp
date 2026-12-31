// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// The devices the MP functional tests put their ranks on: the mock rank devices
// (../mock_device), which run on the host. The tests check the MP plugin; that the
// mock meets the collective contract like a device plugin is checked by
// mock_device_contract_test.cpp.

#pragma once

#include <cstdlib>
#include <optional>
#include <string>
#include <utility>

#include "mock_device.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/mp/collective_contract.hpp"
#include "openvino/runtime/mp/properties.hpp"

namespace ov::mp::tp::tests {

/// A Core in which the mock rank devices are registered.
class TestCore : public ov::Core {
public:
    TestCore() {
        ov::test::mp_mock::register_devices(*this);
    }
};

/// Type of the rank devices.
inline const std::string& rank_device_type() {
    static const std::string type = ov::test::mp_mock::device_type;
    return type;
}

/// "<type>.<rank>": the devices of the ranks, in rank order.
inline std::string rank_device(size_t rank) {
    return rank_device_type() + "." + std::to_string(rank);
}

/// The MP device name for `world_size` ranks on the first rank devices.
inline std::string mp_device(size_t world_size) {
    std::string name = "MP:";
    for (size_t rank = 0; rank < world_size; ++rank)
        name += (rank == 0 ? "" : ",") + rank_device(rank);
    return name;
}

/// The parallelism every MP compile_model has to state.
inline std::pair<std::string, ov::Any> tensor_parallel() {
    return ov::mp::parallelism(ov::mp::Parallelism::TENSOR);
}

/// Sets an environment variable for the lifetime of the object, then restores what it was.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const std::string& value) : m_name(name) {
        if (const char* previous = std::getenv(name))
            m_previous = previous;
        set(value.c_str());
    }
    ~ScopedEnv() {
        if (m_previous) {
            set(m_previous->c_str());
        } else {
#ifdef _WIN32
            _putenv_s(m_name, "");
#else
            unsetenv(m_name);
#endif
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    void set(const char* value) const {
#ifdef _WIN32
        _putenv_s(m_name, value);
#else
        setenv(m_name, value, 1);
#endif
    }

    const char* m_name;
    std::optional<std::string> m_previous;
};

}  // namespace ov::mp::tp::tests

// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdlib>
#include <string>
#include <utility>

class ScopedEnvironmentVariable {
public:
    ScopedEnvironmentVariable(std::string name, const std::string& value) : m_name(std::move(name)) {
        if (const char* previous = std::getenv(m_name.c_str())) {
            m_had_previous = true;
            m_previous = previous;
        }
#ifdef _WIN32
        _putenv_s(m_name.c_str(), value.c_str());
#else
        ::setenv(m_name.c_str(), value.c_str(), 1);
#endif
    }

    ~ScopedEnvironmentVariable() {
#ifdef _WIN32
        _putenv_s(m_name.c_str(), m_had_previous ? m_previous.c_str() : "");
#else
        if (m_had_previous) {
            ::setenv(m_name.c_str(), m_previous.c_str(), 1);
        } else {
            ::unsetenv(m_name.c_str());
        }
#endif
    }

    ScopedEnvironmentVariable(const ScopedEnvironmentVariable&) = delete;
    ScopedEnvironmentVariable& operator=(const ScopedEnvironmentVariable&) = delete;

private:
    std::string m_name;
    std::string m_previous;
    bool m_had_previous = false;
};

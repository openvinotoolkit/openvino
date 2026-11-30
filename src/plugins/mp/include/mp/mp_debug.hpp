// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <iostream>
#include <ostream>
#include <sstream>
#include <string>

#include "openvino/core/log_util.hpp"

namespace ov {
namespace mp {

inline std::ostream& log_stream() {
    return std::cout;
}

/// Writes one message whole to std::cout or the MP_LOG_TO_FILE file, flushed. Defined with the config.
void write_log(const std::string& message);

/// One diagnostic message, written in one piece when the statement ends: the rank threads log concurrently.
class LogLine {
public:
    ~LogLine() {
        write_log(m_message.str());
    }
    std::ostringstream& stream() {
        return m_message;
    }

private:
    std::ostringstream m_message;
};

/// Collects one message and hands it to the core logger on destruction.
/// Used for the few warnings that report a real configuration problem and so
/// have to reach the user in a release build, where the debug macros below
/// compile away.
class AlwaysWarn {
public:
    ~AlwaysWarn() {
        ov::util::log_message(m_message.str());
    }
    std::ostringstream& stream() {
        return m_message;
    }

private:
    std::ostringstream m_message;
};

}  // namespace mp
}  // namespace ov

// ---------------------------------------------------------------------------
// Call-site macros.
//
// Everything here keys off MP_DEBUG_CONFIG, which CMake defines from
// ENABLE_MP_DEBUG_CAPS -- one switch for the whole plugin. The option
// table in options.inl uses the same switch, so a debug option either exists
// everywhere or nowhere; there is no build in which one is settable and
// silently ignored.
//
// Without it the debug options have no getters at all, so every use of one has
// to go through MP_DEBUG_OPT, which substitutes the release-build value
// instead of touching the config. The conditions then fold to constants and
// the guarded code disappears with them.
//
// Note: the macros below name ov::mp::MPConfig, so a translation unit that
// uses them has to include "mp/mp_config.hpp" (which includes this file).
// ---------------------------------------------------------------------------

#ifdef MP_DEBUG_CONFIG

#    define MP_DEBUG_IF(cond)  if (cond)
#    define MP_DEBUG_CODE(...) __VA_ARGS__

/// The value of a per-model debug option, or `release_value` where the option
/// does not exist. `config` is any MPConfig, `option` the bare property name.
#    define MP_DEBUG_OPT(config, option, release_value) ((config).get_##option())

/// The same for a global debug option, which has a static getter and no
/// config object.
#    define MP_DEBUG_GLOBAL_OPT(option, release_value) (ov::mp::MPConfig::get_##option())

#    define MP_LOG_RAW(level)                         \
        if (ov::mp::MPConfig::verbosity() >= (level)) \
        ov::mp::LogLine{}.stream()

#else

#    define MP_DEBUG_IF(cond) if (false)
#    define MP_DEBUG_CODE(...)
#    define MP_DEBUG_OPT(config, option, release_value) (release_value)
#    define MP_DEBUG_GLOBAL_OPT(option, release_value)  (release_value)
#    define MP_LOG_RAW(level) \
        if (false)            \
        ov::mp::log_stream()

#endif

/// Whether the requested verbosity is in effect. Reads the process-global
/// option, so it works from code that has no config object at hand.
#define MP_VERBOSE_AT_LEAST(level) (ov::mp::MPConfig::verbosity() >= (level))

/// Errors that must never be silent, down to per-call tracing. `MP_LOG_ERR`
/// and `MP_LOG_WARN` are for things a user needs to see; the rest are for
/// whoever is debugging the plugin.
#define MP_LOG_ERR   MP_LOG_RAW(ov::log::Level::ERR)
#define MP_LOG_WARN  MP_LOG_RAW(ov::log::Level::WARNING)
#define MP_LOG_INFO  MP_LOG_RAW(ov::log::Level::INFO)
#define MP_LOG_DEBUG MP_LOG_RAW(ov::log::Level::DEBUG)
#define MP_LOG_TRACE MP_LOG_RAW(ov::log::Level::TRACE)

/// A warning the user sees in every build type. Not gated by the verbosity:
/// these report a real configuration problem, not a diagnostic.
#define MP_WARN_ALWAYS ov::mp::AlwaysWarn{}.stream()

/// Output an explicitly requested diagnostic prints whatever the verbosity.
#define MP_REPORT ov::mp::LogLine{}.stream()

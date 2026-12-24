// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

//
// Class for pretty-logging.
//

#pragma once

#include <atomic>
#include <iostream>
#include <sstream>

#include "openvino/runtime/properties.hpp"

namespace intel_npu {

//
// Logger
//

std::string printFormattedCStr(const char* fmt, ...)
#if defined(__clang__)
    ;
#elif defined(__GNUC__) || defined(__GNUG__)
    __attribute__((format(printf, 1, 2)));
#else
    ;
#endif

class Logger {
public:
    static Logger& global();

    Logger(const char* name, ov::log::Level lvl = ov::log::Level::NO);
    Logger(const std::string&, ov::log::Level lvl = ov::log::Level::NO) = delete;
    Logger(const std::string_view& name, ov::log::Level lvl = ov::log::Level::NO) = delete;
    // std::atomic is not copyable, so the copy operations read the level explicitly
    Logger(const Logger& log) : _name(log._name), _logLevel(log.level()) {}
    Logger& operator=(const Logger& log) {
        _name = log._name;
        setLevel(log.level());
        return *this;
    }

    Logger clone(const char* name) const;
    Logger clone(const std::string& name) const = delete;
    Logger clone(const std::string_view& name) const = delete;

    void setName(const std::string& name) = delete;
    void setName(const std::string_view& name) = delete;

    auto name() const {
        return _name;
    }

    void setName(const char* name) {
        _name = name;
    }

    // the level can be changed by one thread while others check it, a relaxed access is enough: it orders nothing else
    ov::log::Level level() const {
        return _logLevel.load(std::memory_order_relaxed);
    }

    Logger& setLevel(ov::log::Level lvl) {
        _logLevel.store(lvl, std::memory_order_relaxed);
        return *this;
    }

    bool isActive(ov::log::Level msgLevel) const;

    template <typename... Args>
    void error(const char* format, Args&&... args) const {
        addEntryPacked(ov::log::Level::ERR, format, std::forward<Args>(args)...);
    }

    template <typename... Args>
    void warning(const char* format, Args&&... args) const {
        addEntryPacked(ov::log::Level::WARNING, format, std::forward<Args>(args)...);
    }

    template <typename... Args>
    void info(const char* format, Args&&... args) const {
        addEntryPacked(ov::log::Level::INFO, format, std::forward<Args>(args)...);
    }

    template <typename... Args>
    void debug(const char* format, Args&&... args) const {
        addEntryPacked(ov::log::Level::DEBUG, format, std::forward<Args>(args)...);
    }

    template <typename... Args>
    void trace(const char* format, Args&&... args) const {
        addEntryPacked(ov::log::Level::TRACE, format, std::forward<Args>(args)...);
    }

private:
    void addEntryPackedActive(ov::log::Level msgLevel, const std::string_view msg) const;

    template <typename... Args>
    void addEntryPacked(ov::log::Level msgLevel, const char* format, Args&&... args) const {
        if (!isActive(msgLevel)) {
            return;
        }
        addEntryPackedActive(msgLevel, printFormattedCStr(format, std::forward<Args>(args)...));
    }

    void addEntryPacked(ov::log::Level msgLevel, const char* msg) const {
        if (!isActive(msgLevel)) {
            return;
        }
        addEntryPackedActive(msgLevel, msg);
    }

private:
    const char* _name;
    std::atomic<ov::log::Level> _logLevel{ov::log::Level::NO};
};

}  // namespace intel_npu

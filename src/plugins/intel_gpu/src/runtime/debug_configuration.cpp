// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include <iostream>
#include <fstream>
#include <mutex>
#include <streambuf>
#include <string>
#include <string_view>

namespace ov::intel_gpu {
namespace {
// Collects what one thread writes and hands every finished line to the verbose stream in one locked write.
class LineBuffer : public std::streambuf {
public:
    ~LineBuffer() override {
        write_through(m_pending.size());
    }

protected:
    int_type overflow(int_type ch) override {
        if (!traits_type::eq_int_type(ch, traits_type::eof())) {
            const char c = traits_type::to_char_type(ch);
            xsputn(&c, 1);
        }
        return traits_type::not_eof(ch);
    }

    std::streamsize xsputn(const char* s, std::streamsize n) override {
        const std::string_view chunk(s, static_cast<size_t>(n));
        const auto newline = chunk.rfind('\n');
        m_pending.append(chunk);
        if (newline != std::string_view::npos) {
            write_through(m_pending.size() - chunk.size() + newline + 1);
        }
        return n;
    }

private:
    void write_through(size_t count) {
        if (count == 0) {
            return;
        }
        {
            static std::mutex mutex;
            std::lock_guard<std::mutex> lock(mutex);
            get_verbose_stream().write(m_pending.data(), static_cast<std::streamsize>(count)).flush();
        }
        m_pending.erase(0, count);
    }

    std::string m_pending;
};

// Trivially destructible, so a statement logged by a later destructor of the thread can still read it.
thread_local bool line_stream_destroyed = false;

class LineStream : public std::ostream {
public:
    LineStream() : std::ostream(nullptr) {
        rdbuf(&m_buffer);
    }
    ~LineStream() override {
        line_stream_destroyed = true;
    }

private:
    LineBuffer m_buffer;
};
}  // namespace

std::ostream& get_verbose_stream() {
#ifdef GPU_DEBUG_CONFIG
    if (!ExecutionConfig::get_log_to_file().empty()) {
        static std::ofstream fout;
        if (!fout.is_open()) {
            fout.open(ExecutionConfig::get_log_to_file());
        }
        return fout;
    }
    return std::cout;

#else
    return std::cout;
#endif
}

std::ostream& get_thread_safe_verbose_stream() {
    if (line_stream_destroyed) {
        return get_verbose_stream();
    }
    thread_local LineStream stream;
    return stream;
}
}  // namespace ov::intel_gpu

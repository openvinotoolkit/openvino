// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_section_io.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

#include "openvino/core/coordinate.hpp"
#include "openvino/core/except.hpp"

namespace ov::mp::hsm {

using ov::runtime::hsm::Section;
using ov::runtime::hsm::SectionSink;

namespace {

// Get area of a stream-backed section; a larger read goes straight into the caller's buffer.
constexpr size_t stream_chunk_size = 64 * 1024;

// Seekable view of the section being written: appends go through the writer's sink, so it keeps its own size
// accounting, while a write behind the end overwrites the bytes already in the destination. Seeks are limited to
// [0, bytes appended].
class SectionWindowBuf final : public std::streambuf {
public:
    SectionWindowBuf(std::ostream& destination, const SectionSink& sink)
        : m_destination(destination),
          m_sink(sink),
          m_start(destination.tellp()) {}

protected:
    std::streamsize xsputn(const char* data, std::streamsize count) override {
        if (count <= 0) {
            return 0;
        }
        auto left = static_cast<size_t>(count);
        if (m_pos < m_high) {
            const auto patch = std::min(left, m_high - m_pos);
            m_destination.seekp(m_start + static_cast<std::streamoff>(m_pos));
            m_destination.write(data, static_cast<std::streamsize>(patch));
            m_destination.seekp(m_start + static_cast<std::streamoff>(m_high));
            if (!m_destination) {
                return 0;
            }
            data += patch;
            left -= patch;
            m_pos += patch;
        }
        if (left > 0) {
            m_sink({reinterpret_cast<const std::byte*>(data), left});
            m_pos += left;
            m_high += left;
            if (!m_destination) {
                return 0;
            }
        }
        return count;
    }

    int_type overflow(int_type ch) override {
        if (traits_type::eq_int_type(ch, traits_type::eof())) {
            return traits_type::not_eof(ch);
        }
        const char c = traits_type::to_char_type(ch);
        return xsputn(&c, 1) == 1 ? ch : traits_type::eof();
    }

    pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which) override {
        if ((which & std::ios_base::out) == 0) {
            return pos_type(off_type(-1));
        }
        off_type base = 0;
        if (dir == std::ios_base::cur) {
            base = static_cast<off_type>(m_pos);
        } else if (dir == std::ios_base::end) {
            base = static_cast<off_type>(m_high);
        } else if (dir != std::ios_base::beg) {
            return pos_type(off_type(-1));
        }
        const auto target = base + off;
        if (target < 0 || static_cast<size_t>(target) > m_high) {
            return pos_type(off_type(-1));
        }
        m_pos = static_cast<size_t>(target);
        return pos_type(target);
    }

    pos_type seekpos(pos_type pos, std::ios_base::openmode which) override {
        return seekoff(static_cast<off_type>(pos), std::ios_base::beg, which);
    }

private:
    std::ostream& m_destination;
    const SectionSink& m_sink;
    std::streampos m_start;
    size_t m_pos = 0;
    size_t m_high = 0;
};

}  // namespace

OstreamSectionEncoder::OstreamSectionEncoder(std::ostream& destination, Producer producer)
    : m_destination(destination),
      m_producer(std::move(producer)) {}

void OstreamSectionEncoder::encode(const SectionSink& sink) const {
    SectionWindowBuf window{m_destination, sink};
    std::ostream stream{&window};
    m_producer(stream);
    OPENVINO_ASSERT(stream && m_destination, "[MP] HSM writer: failed to write a section through a std::ostream");
}

SectionStreamBuf::SectionStreamBuf(const Section& section) : m_section(section) {
    if (const auto view = m_section.view(); !view.empty()) {
        auto* begin = const_cast<char*>(reinterpret_cast<const char*>(view.data()));
        setg(begin, begin, begin + view.size());
        m_in_memory = true;
    }
}

SectionStreamBuf::int_type SectionStreamBuf::underflow() {
    if (gptr() < egptr()) {
        return traits_type::to_int_type(*gptr());
    }
    if (m_in_memory || m_next >= m_section.size()) {
        return traits_type::eof();
    }
    const auto length = std::min(stream_chunk_size, m_section.size() - m_next);
    m_chunk.resize(length);
    if (!m_section.read(m_next, length, m_chunk.data())) {
        return traits_type::eof();
    }
    m_next += length;
    setg(m_chunk.data(), m_chunk.data(), m_chunk.data() + length);
    return traits_type::to_int_type(*gptr());
}

std::streamsize SectionStreamBuf::xsgetn(char* data, std::streamsize count) {
    std::streamsize done = 0;
    while (done < count) {
        if (const auto buffered = egptr() - gptr(); buffered > 0) {
            const auto length = std::min<std::streamsize>(buffered, count - done);
            std::memcpy(data + done, gptr(), static_cast<size_t>(length));
            setg(eback(), gptr() + length, egptr());
            done += length;
        } else if (m_in_memory || m_next >= m_section.size()) {
            break;
        } else if (const auto wanted = static_cast<size_t>(count - done); wanted >= stream_chunk_size) {
            const auto length = std::min(wanted, m_section.size() - m_next);
            if (!m_section.read(m_next, length, data + done)) {
                break;
            }
            m_next += length;
            done += static_cast<std::streamsize>(length);
        } else if (traits_type::eq_int_type(underflow(), traits_type::eof())) {
            break;
        }
    }
    return done;
}

std::streamsize SectionStreamBuf::showmanyc() {
    const auto remaining =
        static_cast<std::streamsize>(egptr() - gptr()) +
        (m_in_memory ? 0 : static_cast<std::streamsize>(m_section.size() - std::min(m_next, m_section.size())));
    return remaining > 0 ? remaining : -1;
}

SectionStreamBuf::pos_type SectionStreamBuf::seekoff(off_type off,
                                                     std::ios_base::seekdir dir,
                                                     std::ios_base::openmode which) {
    if ((which & std::ios_base::in) == 0) {
        return pos_type(off_type(-1));
    }
    const auto size = static_cast<off_type>(m_section.size());
    const auto current = m_in_memory ? static_cast<off_type>(gptr() - eback())
                                     : static_cast<off_type>(m_next) - static_cast<off_type>(egptr() - gptr());
    off_type base = 0;
    if (dir == std::ios_base::cur) {
        base = current;
    } else if (dir == std::ios_base::end) {
        base = size;
    } else if (dir != std::ios_base::beg) {
        return pos_type(off_type(-1));
    }
    const auto target = base + off;
    if (target < 0 || target > size) {
        return pos_type(off_type(-1));
    }
    if (m_in_memory) {
        setg(eback(), eback() + target, egptr());
    } else {
        m_next = static_cast<size_t>(target);
        setg(nullptr, nullptr, nullptr);
    }
    return pos_type(target);
}

SectionStreamBuf::pos_type SectionStreamBuf::seekpos(pos_type pos, std::ios_base::openmode which) {
    return seekoff(static_cast<off_type>(pos), std::ios_base::beg, which);
}

ov::Tensor section_tensor(const Section& section, const ov::Tensor& container) {
    const auto size = section.size();
    if (size == 0) {
        return {};
    }
    if (const auto view = section.view(); !view.empty() && container &&
                                          container.get_element_type() == ov::element::u8 &&
                                          container.get_shape().size() == 1) {
        const auto* base = static_cast<const std::byte*>(container.data());
        if (view.data() >= base && view.data() + view.size() <= base + container.get_byte_size()) {
            const auto begin = static_cast<size_t>(view.data() - base);
            return ov::Tensor(container, ov::Coordinate{begin}, ov::Coordinate{begin + view.size()});
        }
    }
    ov::Tensor tensor(ov::element::u8, ov::Shape{size});
    OPENVINO_ASSERT(section.read(tensor.data()), "[MP] HSM reader: failed to read a section");
    return tensor;
}

}  // namespace ov::mp::hsm

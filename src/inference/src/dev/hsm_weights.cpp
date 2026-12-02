// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/hsm_weights.hpp"

#include <exception>
#include <ios>
#include <streambuf>
#include <utility>

#include "openvino/core/except.hpp"
#include "openvino/runtime/shared_buffer.hpp"

namespace ov::runtime::hsm {
inline namespace v1 {
namespace {

// Forwards every write to the sink without storing it; an empty sink only counts. Reports tellp(), never seeks.
class SinkStreamBuf final : public std::streambuf {
public:
    explicit SinkStreamBuf(const SectionSink& sink) : m_sink{sink} {}

    size_t size() const noexcept {
        return static_cast<size_t>(m_pos);
    }

    // std::ostream turns a throwing streambuf into badbit and drops the exception; this restores it.
    void rethrow_if_failed() const {
        if (m_error) {
            std::rethrow_exception(m_error);
        }
    }

protected:
    std::streamsize xsputn(const char* data, std::streamsize count) override {
        if (m_sink) {
            try {
                m_sink({reinterpret_cast<const std::byte*>(data), static_cast<size_t>(count)});
            } catch (...) {
                m_error = std::current_exception();
                return 0;
            }
        }
        m_pos += count;
        return count;
    }

    int_type overflow(int_type ch) override {
        if (!traits_type::eq_int_type(ch, traits_type::eof())) {
            const auto c = traits_type::to_char_type(ch);
            if (xsputn(&c, 1) != 1) {
                return traits_type::eof();
            }
        }
        return traits_type::not_eof(ch);
    }

    pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode) override {
        return off == 0 && dir == std::ios_base::cur ? pos_type(m_pos) : pos_type(off_type(-1));
    }

private:
    const SectionSink& m_sink;
    off_type m_pos = 0;
    std::exception_ptr m_error;
};

size_t run(const WeightsEncoder::Producer& producer, const SectionSink& sink) {
    SinkStreamBuf buf{sink};
    std::ostream out{&buf};
    try {
        producer(out);
    } catch (...) {
        // The sink's failure is the cause; the producer may only have reacted to the broken stream.
        buf.rethrow_if_failed();
        throw;
    }
    out.flush();
    buf.rethrow_if_failed();
    OPENVINO_ASSERT(out.good(), "HSM weights producer failed to write the weights");
    return buf.size();
}

}  // namespace

WeightsEncoder::WeightsEncoder(Producer producer) : m_producer{std::move(producer)} {
    OPENVINO_ASSERT(m_producer, "HSM weights encoder requires a producer");
}

void WeightsEncoder::encode(const SectionSink& sink) const {
    run(m_producer, sink);
}

size_t WeightsEncoder::size() const {
    return run(m_producer, {});
}

std::optional<std::shared_ptr<ov::AlignedBuffer>> decode_weights(const Section& section,
                                                                 std::shared_ptr<ov::AlignedBuffer> source_blob) {
    if (section.size() == 0) {
        return std::shared_ptr<ov::AlignedBuffer>{};
    }
    if (const auto view = section.view(); source_blob && !view.empty()) {
        return std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
            const_cast<std::byte*>(view.data()),
            view.size(),
            std::move(source_blob));
    }
    auto buffer = std::make_shared<ov::AlignedBuffer>(section.size());
    return section.read(buffer->get_ptr()) ? std::optional(std::move(buffer)) : std::nullopt;
}

}  // namespace v1
}  // namespace ov::runtime::hsm

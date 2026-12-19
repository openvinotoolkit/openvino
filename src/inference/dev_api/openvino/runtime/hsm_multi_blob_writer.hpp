// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <optional>
#include <ostream>
#include <span>
#include <system_error>
#include <variant>

#include "openvino/runtime/common.hpp"
#include "openvino/runtime/hsm_deferred_writer.hpp"
#include "openvino/runtime/hsm_format.hpp"
#include "openvino/runtime/hsm_writer.hpp"

namespace ov::runtime::hsm {
inline namespace v1 {

/**
 * @brief Writes a multi-blob file into a borrowed stream or buffer: shared-context blobs (#BlobMagic::multi)
 * through its own #IWriter interface, model blobs through the stream or buffer handed out by #begin_model_blob() /
 * #reserve_model_blob(). Every blob starts at an `ov::util::min_page_alignment` boundary, the gap is zero-filled.
 *
 * The first #add_section() starts a new shared-context blob and #finalize() ends it; shared-context and model
 * blobs may interleave, but no model blob can start while a shared-context blob is open.
 * @note It doesn't check what is written into model blobs. A buffer must start at an
 * `ov::util::min_page_alignment` boundary of the file it becomes.
 */
class OPENVINO_RUNTIME_API MultiBlobWriter final : public IWriter {
public:
    /**
     * @brief Opens a writer on @p stream; blobs start at its current position, aligned.
     * @param stream Must stay valid while the writer is used, and be seekable.
     * @return std::nullopt if @p stream is not good or can't report its position.
     */
    static std::optional<MultiBlobWriter> open(std::ostream& stream);

    /**
     * @brief Opens a writer on @p dst; blobs start at `dst[0]`.
     * @param dst Must stay valid while the writer is used.
     * @return std::nullopt if @p dst has no data.
     */
    static std::optional<MultiBlobWriter> open(std::span<std::byte> dst);

    MultiBlobWriter(const MultiBlobWriter&) = delete;
    MultiBlobWriter& operator=(const MultiBlobWriter&) = delete;
    MultiBlobWriter(MultiBlobWriter&&) noexcept = default;
    MultiBlobWriter& operator=(MultiBlobWriter&&) noexcept = default;

    /**
     * @brief Adds a section to the open shared-context blob, starting a new one if none is open.
     * @return false if the blob can't be started (no room left, a failed stream) or the section is rejected; a
     * rejected first section leaves no blob open. See also IWriter::add_section().
     * @throw std::ios_base::failure (or what the stream's buffer throws) if the stream has exceptions enabled and
     * fails while the blob is started.
     */
    bool add_section(DeviceId device,
                     SectionTagReserved tag,
                     ov::util::MemoryView payload,
                     SectionAlignment align = {}) override;
    bool add_section(DeviceId device,
                     SectionTagReserved tag,
                     size_t size,
                     SectionEncoderPtr encoder,
                     SectionAlignment align = {}) override;
    bool add_section(DeviceId device,
                     SectionTagReserved tag,
                     SectionEncoderPtr encoder,
                     SectionAlignment align = {}) override;

    /**
     * @brief Writes and closes the open shared-context blob; does nothing if none is open.
     * If writing fails (an error or an exception), the blob is rolled back: the bytes written for it are zero-filled
     * and the write position moves back to its start, so the next blob takes its place. A stream's error state is
     * cleared first; if zero-filling fails too, the stream is left failed.
     * @return See DeferredWriter::finalize().
     */
    std::error_code finalize() override;

    /**
     * @brief Starts a new model blob and returns the stream to write it to.
     * Every call starts a new blob: the stream is zero-padded from its current position to the next
     * `ov::util::min_page_alignment` boundary and left there. Write exactly one blob per call; the last blob is not
     * padded.
     * @throw ov::Exception if this writer was opened on a buffer, or a shared-context blob is open.
     */
    std::ostream& begin_model_blob();

    /**
     * @brief Starts a new model blob of exactly @p size bytes and returns the part of the buffer to write it to.
     * Every call starts a new blob at the next `ov::util::min_page_alignment` boundary; the gap is zero-filled.
     * @throw ov::Exception if this writer was opened on a stream, a shared-context blob is open, or the blob
     * doesn't fit the rest of the buffer.
     */
    std::span<std::byte> reserve_model_blob(size_t size);

    /**
     * @brief Rolls back the model blob started by the last #begin_model_blob() / #reserve_model_blob() - call it when
     * writing that blob failed. Only what was written for the blob is zero-filled, and the next blob starts in its
     * place. For a buffer that is the reserved part; for a stream, up to its current position, so don't seek back
     * before calling. Does nothing if no such blob is pending (nothing handed out yet, already discarded, or a
     * shared-context blob started since).
     * @note A stream's error state is cleared first; if zero-filling fails too, the stream is left failed.
     */
    void discard();

private:
    using Destination = std::variant<std::ostream*, std::span<std::byte>>;

    struct DiscardTarget {
        size_t start;
        std::optional<size_t> end;  // end of what was written: known for a buffer, for a stream see discard()
    };

    explicit MultiBlobWriter(Destination destination) noexcept;

    static bool is_shared_context_section(DeviceId device, SectionTagReserved tag) noexcept;
    std::optional<size_t> start_blob();
    void rollback(size_t start, std::optional<size_t> end) noexcept;
    DeferredWriter* writer();
    template <class AddSection>
    bool add_to_writer(DeviceId device, SectionTagReserved tag, AddSection&& add);

    Destination m_destination;                      // borrowed
    size_t m_buffer_used;                           // bytes of the buffer used so far
    std::optional<DeferredWriter> m_writer;         // writes the open shared-context blob; one per blob
    size_t m_writer_start;                          // where that blob starts: stream position or buffer offset
    std::optional<DiscardTarget> m_discard_target;  // the last handed-out model blob, for discard()
};

}  // namespace v1
}  // namespace ov::runtime::hsm

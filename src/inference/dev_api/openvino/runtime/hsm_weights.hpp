// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief Codec for the model weights stored in a pointer-mode #weights_tag section.
 * @file openvino/runtime/hsm_weights.hpp
 *
 * @par Section
 * - Identified by `(device, #weights_tag)`, where `device` is the device that produced the weights.
 * - #ManifestEntry::tag_reserved and #ManifestEntry::pointer_reserved are zero.
 * - #ManifestEntry::offset is chosen by the writer from the alignment passed to IWriter::add_section(); the
 *   codec requires none, a page-aligned offset lets the weights be used straight from a memory-mapped blob.
 *   Padding after the payload is not part of it.
 *
 * @par Payload
 * @verbatim
   ManifestEntry::offset                                           offset + size
   |<---------------------- ManifestEntry::size ---------------------->|
   | weights bytes in the device's own layout, exactly as produced     |
   @endverbatim
 * - Core defines only the framing: the payload is the producer's bytes, unchanged, with no magic, version,
 *   length prefix, checksum or terminator added; its length is #ManifestEntry::size.
 * - The layout of the bytes is owned by the producing device, e.g. the IR `.bin` layout for Template and CPU,
 *   whose model structure references the weights by offsets into this payload.
 * - A zero-size payload carries no weights, e.g. for a model without constants: the encoder accepts it and the
 *   decoder returns a null buffer for it.
 *
 * @par Encoding and decoding
 * - The encoder streams the producer's bytes unchanged to the section at IWriter::finalize() time; the weights
 *   are never held in memory as a whole.
 * - The decoder returns the payload bytes unchanged without interpreting them; they are untrusted input and
 *   must be validated by the device that uses them.
 */

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <ostream>

#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/common.hpp"
#include "openvino/runtime/hsm_reader.hpp"
#include "openvino/runtime/hsm_writer.hpp"

namespace ov::runtime::hsm {
inline namespace v1 {

/** @brief Streams the weights from the producer to the section at IWriter::finalize() time. */
class OPENVINO_RUNTIME_API WeightsEncoder final : public ISectionEncoder {
public:
    /** @brief Writes the weights to the stream, e.g. the weights stream of ov::pass::Serialize; a retried
     * finalize() calls it again, so it must write the same bytes. The stream reports its position (tellp) but does
     * not seek. */
    using Producer = std::function<void(std::ostream&)>;

    explicit WeightsEncoder(Producer producer);

    /** @throw ov::Exception if the producer leaves the stream in a failed state. */
    void encode(const SectionSink& sink) const override;

    /** @brief Number of bytes the producer writes; runs it once and stores nothing.
     * @throw ov::Exception if the producer leaves the stream in a failed state. */
    size_t size() const;

private:
    Producer m_producer;
};

/**
 * @brief Returns the section as a buffer: a zero-copy view of the section when it is addressable and
 * @p source_blob is given, otherwise an owned copy.
 * @param section Section to decode; its tag must be #weights_tag.
 * @param source_blob The buffer the container was opened from; the view keeps it alive, since the weights are used
 * long after the import that decoded them.
 * @return The weights, a null buffer if the section is empty, or `std::nullopt` if it cannot be read.
 */
OPENVINO_RUNTIME_API std::optional<std::shared_ptr<ov::AlignedBuffer>> decode_weights(
    const Section& section,
    std::shared_ptr<ov::AlignedBuffer> source_blob = nullptr);

}  // namespace v1
}  // namespace ov::runtime::hsm

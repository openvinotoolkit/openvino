// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

/**
 * @brief Stream and tensor access to HSM section payloads, for content written to a std::ostream and read from a
 * std::istream - e.g. the compiled blobs of the devices a meta-plugin embeds.
 * @file openvino/runtime/hsm_section_io.hpp
 */

#pragma once

#include <cstddef>
#include <functional>
#include <ostream>
#include <streambuf>
#include <vector>

#include "openvino/runtime/common.hpp"
#include "openvino/runtime/hsm_reader.hpp"
#include "openvino/runtime/hsm_writer.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::runtime::hsm {
inline namespace v1 {

/**
 * @brief Encoder for a section whose content a producer writes to a `std::ostream`, e.g.
 * `ICompiledModel::export_model()` of an embedded device blob.
 * @note The producer gets a seekable window over the section: appends go to the #SectionSink, a write behind the
 * end overwrites bytes already in the destination (a nested HSM writer patching its own header), and positions are
 * relative to the section start.
 */
class OPENVINO_RUNTIME_API OstreamSectionEncoder final : public ISectionEncoder {
public:
    using Producer = std::function<void(std::ostream&)>;

    /// @p destination is the seekable stream the #IWriter writes into; it must outlive #IWriter::finalize().
    OstreamSectionEncoder(std::ostream& destination, Producer producer);

    void encode(const SectionSink& sink) const override;

private:
    std::ostream& m_destination;
    Producer m_producer;
};

/**
 * @brief Read-only, seekable `std::streambuf` over one section's payload: an importer that reads a `std::istream`
 * reads the section in place - without a copy when the #Section is backed by a buffer - and never past its end.
 * Positions are relative to the section start.
 */
class OPENVINO_RUNTIME_API SectionStreamBuf final : public std::streambuf {
public:
    explicit SectionStreamBuf(const Section& section);

protected:
    int_type underflow() override;
    std::streamsize xsgetn(char* data, std::streamsize count) override;
    std::streamsize showmanyc() override;
    pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which) override;
    pos_type seekpos(pos_type pos, std::ios_base::openmode which) override;

private:
    Section m_section;
    bool m_in_memory = false;   // the get area is the whole section
    size_t m_next = 0;          // otherwise: section offset of the first byte after the get area
    std::vector<char> m_chunk;  // otherwise: the get area
};

/**
 * @brief The section's payload as a u8 tensor: a view into @p container when the section lies inside it (no copy,
 * e.g. of a mapped blob), otherwise an owned copy; an empty tensor for an empty section.
 */
OPENVINO_RUNTIME_API ov::Tensor section_tensor(const Section& section, const ov::Tensor& container = {});

}  // namespace v1
}  // namespace ov::runtime::hsm

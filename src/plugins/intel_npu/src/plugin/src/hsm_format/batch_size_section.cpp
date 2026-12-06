// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/batch_size_section.hpp"

#include <inttypes.h>

namespace intel_npu {

BatchSizeSection::BatchSizeSection(const int64_t batch_size)
    : ISection(SectionTypeCode::BATCH_SIZE, {}, true),
      m_batch_size(batch_size),
      m_logger("BatchSizeSection", Logger::global().level()) {
    m_logger.trace("Section created");
}

std::vector<std::shared_ptr<CREToken>> BatchSizeSection::get_cre_tokens(
    const std::unordered_map<SectionID, std::shared_ptr<ISection>>&
    /*all_registered_sections*/) const {
    m_logger.debug("Added the BATCH_SIZE section type to the CRE");
    return {std::make_shared<SectionType>(get_type())};
}

int64_t BatchSizeSection::get_batch_size() const {
    return m_batch_size;
}

ov::util::MemoryView BatchSizeSection::encode() const {
    m_logger.debug("Encoding batch size %" PRId64, m_batch_size);

    return ov::util::as_memory_view(m_batch_size);
}

ov::runtime::hsm::SectionDecoder<std::shared_ptr<ISection>> BatchSizeSection::decode =
    [](const ov::runtime::hsm::Section& section) -> std::optional<std::shared_ptr<ISection>> {
    const Logger logger("BatchSizeSection", Logger::global().level());
    OPENVINO_ASSERT(section.tag().id() == static_cast<uint32_t>(SectionTypeCode::BATCH_SIZE),
                    "Logic error: the decoder received a section of the wrong type");

    int64_t batch_size;
    if (section.tag().is_pointer()) {
        logger.warning("Malformed section tag: the received tag has pointer type instead of inline");
        return std::nullopt;
    }
    // Inline sections are expected to have a fixed size of 24 bytes. For this reason, we are not checking the two sides
    // to be equal
    if (section.size() < sizeof(batch_size)) {
        logger.warning("Malformed payload: received a payload of size %zu. Expected size: %lu",
                       section.size(),
                       sizeof(batch_size));
        return std::nullopt;
    }

    if (!section.read(0, sizeof(batch_size), &batch_size)) {
        return std::nullopt;
    }
    logger.debug("Read batch size %" PRId64, batch_size);

    return std::make_shared<BatchSizeSection>(batch_size);
};

}  // namespace intel_npu

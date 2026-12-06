// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/compiler_version_section.hpp"

#include <inttypes.h>

namespace intel_npu {

CompilerVersionSection::CompilerVersionSection(const int32_t version)
    : ISection(SectionTypeCode::COMPILER_VERSION, {}, true),
      m_compiler_version(version),
      m_logger("CompilerVersionSection", Logger::global().level()) {
    m_logger.trace("Section created");
}

ov::util::MemoryView CompilerVersionSection::encode() const {
    m_logger.debug("Encoding compiler version %" PRId32, m_compiler_version);

    return ov::util::as_memory_view(m_compiler_version);
}

int32_t CompilerVersionSection::get_compiler_version() const {
    return m_compiler_version;
}

ov::runtime::hsm::SectionDecoder<std::shared_ptr<ISection>> CompilerVersionSection::decode =
    [](const ov::runtime::hsm::Section& section) -> std::optional<std::shared_ptr<ISection>> {
    const Logger logger("CompilerVersionSection", Logger::global().level());
    OPENVINO_ASSERT(section.tag().id() == static_cast<uint32_t>(SectionTypeCode::COMPILER_VERSION),
                    "Logic error: the decoder received a section of the wrong type");

    int32_t compiler_version;
    if (section.tag().is_pointer()) {
        logger.warning("Malformed section tag: the received tag has pointer type instead of inline");
        return std::nullopt;
    }
    // Inline sections are expected to have a fixed size of 24 bytes. For this reason, we are not checking the two sides
    // to be equal
    if (section.size() < sizeof(compiler_version)) {
        logger.warning("Malformed payload: received a payload of size %zu. Expected size: %lu",
                       section.size(),
                       sizeof(compiler_version));
        return std::nullopt;
    }

    if (!section.read(0, sizeof(compiler_version), &compiler_version)) {
        return std::nullopt;
    }
    logger.debug("Read compiler version %" PRId32, compiler_version);

    return std::make_shared<CompilerVersionSection>(compiler_version);
};

}  // namespace intel_npu

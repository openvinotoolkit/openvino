// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/encrypted_schedules_flag_section.hpp"

#include <inttypes.h>

namespace {

constexpr uint8_t FLAG_TRUE_VALUE = 1;
constexpr uint8_t FLAG_FALSE_VALUE = 0;

}  // namespace

namespace intel_npu {

EncryptedSchedulesFlagSection::EncryptedSchedulesFlagSection(const bool applied_encryption)
    : ISection(SectionTypeCode::ENCRYPTED_SCHEDULES_FLAG, {}, true),
      m_flag(applied_encryption),
      m_logger("EncryptedSchedulesFlagSection", Logger::global().level()) {
    m_logger.trace("Section created");
}

std::vector<std::shared_ptr<CREToken>> EncryptedSchedulesFlagSection::get_cre_tokens(
    const std::unordered_map<SectionID, std::shared_ptr<ISection>>&
    /*all_registered_sections*/) const {
    // Blob decryption should be supported by the importer when the blob is encrypted
    if (!m_flag) {
        m_logger.debug("No tokens returned for CRE registration");
        return {};
    }

    OPENVINO_ASSERT(get_id().has_value());
    m_logger.debug("Returned ENCRYPTED_SCHEDULES_FLAG_%u for CRE registration", get_id().value().get_value());
    return {std::make_shared<SectionType>(get_type()), std::make_shared<SectionID>(get_id().value())};
}

ov::util::MemoryView EncryptedSchedulesFlagSection::encode() const {
    m_logger.debug("Encoding the encryption flag %" PRIu8, m_flag);
    return ov::util::as_memory_view(m_flag);
}

bool EncryptedSchedulesFlagSection::get_flag() const {
    return m_flag;
}

void EncryptedSchedulesFlagSection::set_flag(const bool new_value) {
    m_flag = new_value;
}

std::optional<std::shared_ptr<ISection>> EncryptedSchedulesFlagSection::decode(
    const ov::runtime::hsm::Section& section) {
    const Logger logger("EncryptedSchedulesFlagSection", Logger::global().level());
    OPENVINO_ASSERT(section.tag().id() == static_cast<uint32_t>(SectionTypeCode::ENCRYPTED_SCHEDULES_FLAG),
                    "Logic error: the decoder received a section of the wrong type");

    uint8_t flag;
    if (section.tag().is_pointer()) {
        logger.warning("Malformed section tag: the received tag has pointer type instead of inline");
        return std::nullopt;
    }
    // Inline sections are expected to have a fixed size of 24 bytes. For this reason, we are not checking the two sides
    // to be equal
    if (section.size() < sizeof(flag)) {
        logger.warning("Malformed payload: received a payload of size %zu. Expected size: %zu",
                       section.size(),
                       sizeof(flag));
        return std::nullopt;
    }

    if (!section.read(0, sizeof(flag), &flag)) {
        return std::nullopt;
    }
    logger.debug("Read the encryption flag %" PRIu8, flag);

    if (flag != FLAG_TRUE_VALUE && flag != FLAG_FALSE_VALUE) {
        logger.warning("Invalid encryption flag value read while decoding the section. Value: %" PRIu8, flag);
        return std::nullopt;
    }

    return std::make_shared<EncryptedSchedulesFlagSection>(flag);
}

}  // namespace intel_npu

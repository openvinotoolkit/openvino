// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/section_type.hpp"

#include <algorithm>

#include "intel_npu/utils/utils.hpp"
#include "openvino/core/except.hpp"
#include "openvino/util/common_util.hpp"

namespace {

constexpr std::string_view RUNTIME_REQUIREMENTS_SECTION_NAME = "RUNTIME_REQUIREMENTS";
constexpr std::string_view ELF_MAIN_SCHEDULE_SECTION_NAME = "ELF_MAIN_SCHEDULE";
constexpr std::string_view ELF_INIT_SCHEDULES_SECTION_NAME = "ELF_INIT_SCHEDULES";
constexpr std::string_view DYNAMIC_SCHEDULE_SECTION_NAME = "DYNAMIC_SCHEDULE";
constexpr std::string_view IO_LAYOUTS_SECTION_NAME = "IO_LAYOUTS";
constexpr std::string_view BATCH_SIZE_SECTION_NAME = "BATCH_SIZE";
constexpr std::string_view ENCRYPTED_SCHEDULES_FLAG_SECTION_NAME = "ENCRYPTED_SCHEDULES_FLAG";
constexpr std::string_view COMPILER_VERSION_SECTION_NAME = "COMPILER_VERSION";
constexpr std::string_view SCHEDULE_VARIANTS_SECTION_NAME = "SCHEDULE_VARIANTS";

}  // namespace

namespace intel_npu {

SectionType::SectionType(const SectionTypeCode section_type_code) : CREToken(), m_code(section_type_code) {}

SectionTypeCode SectionType::get_code() const {
    return m_code;
}

bool SectionType::operator==(const SectionType& other) const {
    return m_code == other.get_code();
}

bool SectionType::operator!=(const SectionType& other) const {
    return !(*this == other);
}

bool SectionType::operator<(const SectionType& other) const {
    return m_code < other.get_code();
}

std::string SectionType::to_string() const {
    switch (m_code) {
    case SectionTypeCode::RUNTIME_REQUIREMENTS:
        return RUNTIME_REQUIREMENTS_SECTION_NAME.data();
    case SectionTypeCode::ELF_MAIN_SCHEDULE:
        return ELF_MAIN_SCHEDULE_SECTION_NAME.data();
    case SectionTypeCode::ELF_INIT_SCHEDULES:
        return ELF_INIT_SCHEDULES_SECTION_NAME.data();
    case SectionTypeCode::DYNAMIC_SCHEDULE:
        return DYNAMIC_SCHEDULE_SECTION_NAME.data();
    case SectionTypeCode::IO_LAYOUTS:
        return IO_LAYOUTS_SECTION_NAME.data();
    case SectionTypeCode::BATCH_SIZE:
        return BATCH_SIZE_SECTION_NAME.data();
    case SectionTypeCode::ENCRYPTED_SCHEDULES_FLAG:
        return ENCRYPTED_SCHEDULES_FLAG_SECTION_NAME.data();
    case SectionTypeCode::COMPILER_VERSION:
        return COMPILER_VERSION_SECTION_NAME.data();
    case SectionTypeCode::SCHEDULE_VARIANTS:
        return SCHEDULE_VARIANTS_SECTION_NAME.data();
    default:
        return "UNKNOWN";
    }
}

SectionType SectionType::from_string(const std::string_view type) {
    OPENVINO_ASSERT(!type.empty(), "A section type name cannot be empty");
    std::string type_upper = ov::util::to_upper(type);

    if (type_upper == RUNTIME_REQUIREMENTS_SECTION_NAME) {
        return SectionTypeCode::RUNTIME_REQUIREMENTS;
    }
    if (type_upper == ELF_MAIN_SCHEDULE_SECTION_NAME) {
        return SectionTypeCode::ELF_MAIN_SCHEDULE;
    }
    if (type_upper == ELF_INIT_SCHEDULES_SECTION_NAME) {
        return SectionTypeCode::ELF_INIT_SCHEDULES;
    }
    if (type_upper == DYNAMIC_SCHEDULE_SECTION_NAME) {
        return SectionTypeCode::DYNAMIC_SCHEDULE;
    }
    if (type_upper == IO_LAYOUTS_SECTION_NAME) {
        return SectionTypeCode::IO_LAYOUTS;
    }
    if (type_upper == BATCH_SIZE_SECTION_NAME) {
        return SectionTypeCode::BATCH_SIZE;
    }
    if (type_upper == ENCRYPTED_SCHEDULES_FLAG_SECTION_NAME) {
        return SectionTypeCode::ENCRYPTED_SCHEDULES_FLAG;
    }
    if (type_upper == COMPILER_VERSION_SECTION_NAME) {
        return SectionTypeCode::COMPILER_VERSION;
    }
    if (type_upper == SCHEDULE_VARIANTS_SECTION_NAME) {
        return SectionTypeCode::SCHEDULE_VARIANTS;
    }

    OPENVINO_ASSERT(!utils::has_only_digits(type), "A section type name cannot be made exclusively out of digits");
    return SectionTypeCode::UNKNOWN;
}

std::ostream& operator<<(std::ostream& os, const SectionType& type) {
    return os << type.to_string();
}

std::istream& operator>>(std::istream& is, SectionType& type) {
    std::string str;
    is >> str;
    type = SectionType::from_string(str);
    return is;
}

bool is_section_type(const std::shared_ptr<CREToken>& token) {
    return std::dynamic_pointer_cast<SectionType>(token) != nullptr;
}

}  // namespace intel_npu

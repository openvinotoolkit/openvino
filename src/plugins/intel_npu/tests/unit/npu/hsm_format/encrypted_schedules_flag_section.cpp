// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/encrypted_schedules_flag_section.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/test_assertions.hpp"
#include "hsm_format/hsm_sections_registry.hpp"
#include "hsm_format/section_type.hpp"
#include "openvino/runtime/hsm_deferred_writer.hpp"
#include "openvino/runtime/hsm_reader.hpp"
#include "utils.hpp"

using namespace intel_npu;
using testing::_;

namespace {

constexpr size_t FIRST_REGISTERED_SECTION_ID = 0;

static_assert(std::is_convertible_v<decltype(&EncryptedSchedulesFlagSection::decode),
                                    ov::runtime::hsm::SectionDecoder<std::optional<std::shared_ptr<ISection>>>>,
              "EncryptedSchedulesFlagSection::decode must be convertible to "
              "SectionDecoder<std::optional<std::shared_ptr<ISection>>>");

}  // namespace

class EncryptedSchedulesFlagSectionTest : public testing::TestWithParam<bool> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<bool>& obj) {
        return obj.param ? "true" : "false";
    }

protected:
    void SetUp() override {
        encrypted_flag = GetParam();
        section = std::make_shared<EncryptedSchedulesFlagSection>(encrypted_flag);
    }

    bool encrypted_flag;
    std::shared_ptr<EncryptedSchedulesFlagSection> section;
};

TEST_P(EncryptedSchedulesFlagSectionTest, CtorSetsTheRightValue) {
    ASSERT_EQ(section->get_type(), SectionType(SectionTypeCode::ENCRYPTED_SCHEDULES_FLAG));
    ASSERT_EQ(section->get_flag(), encrypted_flag);
}

TEST_P(EncryptedSchedulesFlagSectionTest, SetFlag) {
    section->set_flag(true);
    ASSERT_TRUE(section->get_flag());
    section->set_flag(false);
    ASSERT_FALSE(section->get_flag());
}

/**
 * @brief The section type and ID should be returned as CRE tokens only if the flag is true (meaning that encryption has
 * been applied) and the section has been registered.
 */
TEST_P(EncryptedSchedulesFlagSectionTest, CompatibilityReqsSubexpression) {
    if (encrypted_flag) {
        OV_EXPECT_THROW(section->get_cre_tokens({}), ov::Exception, _);
    } else {
        ASSERT_TRUE(section->get_cre_tokens({}).empty());
    }

    HSMSectionsRegistry registry;
    registry.register_section(section);
    std::vector<std::shared_ptr<CREToken>> requirements = section->get_cre_tokens({});

    if (encrypted_flag) {
        ASSERT_EQ(requirements.size(), 2);
        ASSERT_TRUE(is_section_type(requirements.at(0)));
        ASSERT_TRUE(is_section_id(requirements.at(1)));
        ASSERT_EQ(*std::dynamic_pointer_cast<SectionType>(requirements.at(0)).get(),
                  SectionType(SectionTypeCode::ENCRYPTED_SCHEDULES_FLAG));
        ASSERT_EQ(*std::dynamic_pointer_cast<SectionID>(requirements.at(1)).get(), FIRST_REGISTERED_SECTION_ID);
    } else {
        ASSERT_TRUE(requirements.empty());
    }
}

TEST_P(EncryptedSchedulesFlagSectionTest, NullIndividualReqs) {
    ASSERT_FALSE(section->get_individual_runtime_requirements().has_value());
}

/**
 * @brief No special alignment requirements
 */
TEST_P(EncryptedSchedulesFlagSectionTest, Alignment) {
    const ov::runtime::hsm::SectionAlignment reference({});
    ASSERT_EQ(section->get_alignment().offset_align, reference.offset_align);
    ASSERT_EQ(section->get_alignment().size_align, reference.size_align);
}

TEST_P(EncryptedSchedulesFlagSectionTest, IsInline) {
    ASSERT_TRUE(section->is_inline());
}

/**
 * @brief Only the raw value of the flag should be written
 */
TEST_P(EncryptedSchedulesFlagSectionTest, Write) {
    const ov::util::MemoryView encoded_flag = section->encode();
    ASSERT_EQ(encoded_flag.size(), sizeof(encrypted_flag));

    bool parsed_flag;
    std::memcpy(&parsed_flag, encoded_flag.data(), encoded_flag.size());
    EXPECT_EQ(parsed_flag, encrypted_flag);
}

TEST_P(EncryptedSchedulesFlagSectionTest, Read) {
    ov::runtime::hsm::ManifestEntry manifest_entry =
        create_manifest_entry_of_type(SectionTypeCode::ENCRYPTED_SCHEDULES_FLAG, true);
    std::memcpy(&manifest_entry.inline_bytes, &encrypted_flag, sizeof(encrypted_flag));

    auto read_section = EncryptedSchedulesFlagSection::decode(ov::runtime::hsm::Section(manifest_entry));
    ASSERT_TRUE(read_section);
    auto casted_section = std::dynamic_pointer_cast<EncryptedSchedulesFlagSection>(read_section.value());
    ASSERT_TRUE(casted_section);
    EXPECT_EQ(casted_section->get_flag(), encrypted_flag);
}

TEST_P(EncryptedSchedulesFlagSectionTest, WriteRead) {
    const ov::util::MemoryView encoded_flag = section->encode();
    ASSERT_EQ(encoded_flag.size(), sizeof(encrypted_flag));

    ov::runtime::hsm::ManifestEntry manifest_entry =
        create_manifest_entry_of_type(SectionTypeCode::ENCRYPTED_SCHEDULES_FLAG, true);
    std::memcpy(&manifest_entry.inline_bytes, encoded_flag.data(), encoded_flag.size());

    auto read_section = EncryptedSchedulesFlagSection::decode(ov::runtime::hsm::Section(manifest_entry));
    ASSERT_TRUE(read_section);
    auto casted_section = std::dynamic_pointer_cast<EncryptedSchedulesFlagSection>(read_section.value());
    ASSERT_TRUE(casted_section);
    EXPECT_EQ(casted_section->get_flag(), encrypted_flag);
}

TEST_P(EncryptedSchedulesFlagSectionTest, WrongTagToDecoder) {
    ov::runtime::hsm::ManifestEntry manifest_entry = create_manifest_entry_of_type(SectionTypeCode::BATCH_SIZE, true);
    std::memcpy(&manifest_entry.inline_bytes, &encrypted_flag, sizeof(encrypted_flag));

    OV_EXPECT_THROW(EncryptedSchedulesFlagSection::decode(ov::runtime::hsm::Section(manifest_entry)),
                    ov::Exception,
                    testing::_);
}

TEST_P(EncryptedSchedulesFlagSectionTest, NotInline) {
    ov::runtime::hsm::ManifestEntry manifest_entry =
        create_manifest_entry_of_type(SectionTypeCode::ENCRYPTED_SCHEDULES_FLAG, false);
    std::memcpy(&manifest_entry.inline_bytes, &encrypted_flag, sizeof(encrypted_flag));

    EXPECT_EQ(EncryptedSchedulesFlagSection::decode(ov::runtime::hsm::Section(manifest_entry)), std::nullopt);
}

INSTANTIATE_TEST_SUITE_P(UnitTests,
                         EncryptedSchedulesFlagSectionTest,
                         testing::ValuesIn(std::vector<bool>{true, false}),
                         EncryptedSchedulesFlagSectionTest::getTestCaseName);

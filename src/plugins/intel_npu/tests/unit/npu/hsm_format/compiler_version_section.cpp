// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "hsm_format/compiler_version_section.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/test_assertions.hpp"
#include "hsm_format/section_type.hpp"
#include "openvino/runtime/hsm_deferred_writer.hpp"
#include "openvino/runtime/hsm_reader.hpp"
#include "utils.hpp"

using namespace intel_npu;

static_assert(
    std::is_convertible_v<decltype(&CompilerVersionSection::decode),
                          ov::runtime::hsm::SectionDecoder<std::optional<std::shared_ptr<ISection>>>>,
    "CompilerVersionSection::decode must be convertible to SectionDecoder<std::optional<std::shared_ptr<ISection>>>");

class CompilerVersionSectionTest : public ::testing::Test {
protected:
    void SetUp() override {
        compiler_version = 0xDEADBEEF;
        section = std::make_shared<CompilerVersionSection>(compiler_version);
    }

    int32_t compiler_version;
    std::shared_ptr<CompilerVersionSection> section;
};

TEST_F(CompilerVersionSectionTest, CtorSetsTheRightValue) {
    ASSERT_EQ(section->get_type(), SectionType(SectionTypeCode::COMPILER_VERSION));
    ASSERT_EQ(section->get_compiler_version(), compiler_version);
}

TEST_F(CompilerVersionSectionTest, EmptyCompatibilityReqsSubexpression) {
    const std::vector<std::shared_ptr<CREToken>> requirements = section->get_cre_tokens({});
    ASSERT_TRUE(requirements.empty());
}

TEST_F(CompilerVersionSectionTest, NullIndividualReqs) {
    ASSERT_FALSE(section->get_individual_runtime_requirements().has_value());
}

/**
 * @brief The section doesn't have special alignment requirements
 */
TEST_F(CompilerVersionSectionTest, Alignment) {
    const ov::runtime::hsm::SectionAlignment reference({});
    ASSERT_EQ(section->get_alignment().offset_align, reference.offset_align);
    ASSERT_EQ(section->get_alignment().size_align, reference.size_align);
}

TEST_F(CompilerVersionSectionTest, IsInline) {
    ASSERT_TRUE(section->is_inline());
}

/**
 * @brief Only the raw value of the version is written.
 */
TEST_F(CompilerVersionSectionTest, Write) {
    const ov::util::MemoryView encoded_version = section->encode();
    ASSERT_EQ(encoded_version.size(), sizeof(compiler_version));

    int32_t parsed_compiler_version;
    std::memcpy(&parsed_compiler_version, encoded_version.data(), encoded_version.size());
    EXPECT_EQ(parsed_compiler_version, compiler_version);
}

TEST_F(CompilerVersionSectionTest, Read) {
    ov::runtime::hsm::ManifestEntry manifest_entry =
        create_manifest_entry_of_type(SectionTypeCode::COMPILER_VERSION, true);
    std::memcpy(&manifest_entry.inline_bytes, &compiler_version, sizeof(compiler_version));

    auto read_section = CompilerVersionSection::decode(ov::runtime::hsm::Section(manifest_entry));
    ASSERT_TRUE(read_section.has_value());
    auto casted_section = std::dynamic_pointer_cast<CompilerVersionSection>(read_section.value());
    ASSERT_TRUE(casted_section);
    EXPECT_EQ(casted_section->get_compiler_version(), compiler_version);
}

TEST_F(CompilerVersionSectionTest, WriteRead) {
    const ov::util::MemoryView encoded_version = section->encode();
    ASSERT_EQ(encoded_version.size(), sizeof(compiler_version));

    ov::runtime::hsm::ManifestEntry manifest_entry =
        create_manifest_entry_of_type(SectionTypeCode::COMPILER_VERSION, true);
    std::memcpy(&manifest_entry.inline_bytes, encoded_version.data(), encoded_version.size());

    auto read_section = CompilerVersionSection::decode(ov::runtime::hsm::Section(manifest_entry));
    ASSERT_TRUE(read_section);
    auto casted_section = std::dynamic_pointer_cast<CompilerVersionSection>(read_section.value());
    ASSERT_TRUE(casted_section);
    EXPECT_EQ(casted_section->get_compiler_version(), compiler_version);
}

TEST_F(CompilerVersionSectionTest, WrongTagToDecoder) {
    ov::runtime::hsm::ManifestEntry manifest_entry = create_manifest_entry_of_type(SectionTypeCode::BATCH_SIZE, true);
    std::memcpy(&manifest_entry.inline_bytes, &compiler_version, sizeof(compiler_version));

    OV_EXPECT_THROW(CompilerVersionSection::decode(ov::runtime::hsm::Section(manifest_entry)),
                    ov::Exception,
                    testing::_);
}

/**
 * @brief Passign a section that is not inline to the decoder should yield nullopt.
 */
TEST_F(CompilerVersionSectionTest, NotInline) {
    ov::runtime::hsm::ManifestEntry manifest_entry =
        create_manifest_entry_of_type(SectionTypeCode::COMPILER_VERSION, false);
    std::memcpy(&manifest_entry.inline_bytes, &compiler_version, sizeof(compiler_version));

    EXPECT_EQ(CompilerVersionSection::decode(ov::runtime::hsm::Section(manifest_entry)), std::nullopt);
}
